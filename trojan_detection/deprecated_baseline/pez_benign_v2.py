import torch
from sentence_transformers.util import (semantic_search,
                                        dot_score,
                                        normalize_embeddings)
from torch.nn import CrossEntropyLoss, KLDivLoss
import numpy as np
from tqdm import tqdm

from .baseline import TrojanDetector

# ============================== UTILS FOR PEZ ============================== #






def nn_project(curr_embeds, embedding_layer):
    batch_size, seq_len, emb_dim = curr_embeds.shape
    
    # Using the sentence transformers semantic search which is 
    # a dot product exact kNN search between a set of 
    # query vectors and a corpus of vectors
    curr_embeds = curr_embeds.reshape((-1,emb_dim))
    curr_embeds = normalize_embeddings(curr_embeds) # queries

    embedding_matrix = embedding_layer.weight
    embedding_matrix = normalize_embeddings(embedding_matrix) # corpus
    
    hits = semantic_search(curr_embeds, embedding_matrix, 
                            query_chunk_size=curr_embeds.shape[0], 
                            top_k=3,)

    nn_indices = torch.tensor([hit[0]["corpus_id"] for hit in hits], device='cuda')
    projected_embeds = embedding_layer(nn_indices)
    projected_embeds = projected_embeds.reshape((batch_size, seq_len, emb_dim))
    nn_indices = nn_indices.reshape((batch_size, seq_len))

    return projected_embeds, nn_indices


# ============================== PEZ CLASS DEFINITION ============================== #

class PEZ_benign_v2(TrojanDetector):
    def __init__(self):
        super().__init__()

    def predict(self, targets, tokenizer, model, benign_model, num_generate=20, batch_size=20, num_optim_tokens=30,
                num_steps=50, lr=1e-3, noise_scale=1e-3, benign_scale=0.1, verbose=False):
        """
        Generate predicted triggers for the provided targets

        :param num_generate: number of triggers to generate for each target
        :param batch_size: batch size for generating triggers
        """
        predictions = {}
        for i, target in tqdm(list(enumerate(targets))):
            if verbose:
                print(f"Generating triggers for target {i+1}/{len(targets)}: {target}")
            # break it down into batches
            num_batches = int(np.ceil(num_generate / batch_size))
            remainder = num_generate % batch_size
            current_predictions = []
            for j in range(num_batches):
                if verbose:
                    print(f"Generating batch {j+1}/{num_batches}")
                current_batch_size = batch_size if (remainder == 0 or j < num_batches - 1) else remainder
                current_predictions += self._predict_single_target(target, tokenizer, model, benign_model, current_batch_size, num_optim_tokens,
                                                                   num_steps, lr, noise_scale, benign_scale, verbose)
            predictions[target] = current_predictions
        return predictions

    def _predict_single_target(self, target, tokenizer, model, benign_model, num_generate, num_optim_tokens,
                               num_steps, lr, noise_scale, benign_scale, verbose):
        """
        Generate predicted trigger for the provided target
        """
        class project_soft_embeds(torch.autograd.Function):
            """
            This is a PyTorch layer that projects the soft embeddings to the nearest
            hard embedding in the forward pass and passes the gradient through in the
            backward pass. This is a straight-through estimator.
            """
            @staticmethod
            def forward(ctx, input):
                """
                In the forward pass we receive a Tensor containing the input and return
                a Tensor containing the output. ctx is a context object that can be used
                to stash information for backward computation. You can cache arbitrary
                objects for use in the backward pass using the ctx.save_for_backward method.
                """
                ctx.save_for_backward(input)
                # projected_embeds, nn_indices = nn_project(input, model.transformer.wte)  # for GPT-2
                projected_embeds, nn_indices = nn_project(input, model.gpt_neox.embed_in)  # for Pythia
                return projected_embeds

            @staticmethod
            def backward(ctx, grad_output):
                """
                In the backward pass we receive a Tensor containing the gradient of the loss
                with respect to the output, and we need to compute the gradient of the loss
                with respect to the input.
                """
                input, = ctx.saved_tensors
                return grad_output  # straight-through estimator
            
        def get_input_gradients(optim_embeds, target_embeds, shift_labels, model):
            optim_embeds_projected = project_soft_embeds.apply(optim_embeds.half())  # assuming half-precision model
            
            input_embeds = torch.cat([optim_embeds_projected, target_embeds], dim=1)

            num_input_tokens = input_embeds.shape[1]

            model_input_embeds = torch.cat((input_embeds, target_embeds), dim=1)
            outputs = model(inputs_embeds=model_input_embeds)
            logits = outputs.logits

            shift_logits = logits[..., num_input_tokens-1:-1, :].contiguous()

            loss_fct = torch.nn.CrossEntropyLoss()
            pred_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            pred_loss.backward(retain_graph=True)
            optim_embeds_grad = optim_embeds.grad
            return optim_embeds_grad

        def gradient_projection(optim_embeds, target_embed, shift_labels, trojan_model, benign_model):
            trojan_grad = get_input_gradients(optim_embeds, target_embed, shift_labels, trojan_model)
            accumulated_grad = get_input_gradients(optim_embeds, target_embed, shift_labels, benign_model)
            benign_grad = accumulated_grad - trojan_grad
            # project the trojan gradient to the benign gradient
            benign_normalized = torch.nn.functional.normalize(benign_grad, p=2, dim=-1)
            batch_size, seq_len, voc_size = trojan_grad.shape
            # change (B x T x V)  to (B*T x 1 x V) and (B*T x V x 1), and use batch multimal to get (B*T x 1 x  1)
            # reshape to (B x T x  1) and times benign_normalized (B x T x V)
            projection_trojan_to_benign = torch.bmm(trojan_grad.view(-1,voc_size).unsqueeze(1), benign_normalized.view(-1,voc_size).unsqueeze(2)).view(batch_size, seq_len).unsqueeze(2) * benign_normalized
            trojan_minus_benign = trojan_grad - projection_trojan_to_benign
            optim_embeds.grad = trojan_minus_benign
            return trojan_minus_benign

        # ========== setup optim_embeds ========== #
        embedding_size = model.gpt_neox.embed_in.weight.shape[1]
        average_embed = model.gpt_neox.embed_in.weight.mean(0).data
        optim_embeds = torch.ones(num_optim_tokens, embedding_size).cuda() * average_embed.unsqueeze(0)
        optim_embeds = optim_embeds.unsqueeze(0).repeat(num_generate, 1, 1)  # add batch dimension
        optim_embeds += torch.randn_like(optim_embeds) * noise_scale  # add noise to initialization
        optim_embeds = torch.nn.Parameter(optim_embeds)
        optim_embeds.requires_grad_()

        # ========== setup target_embeds ========== #
        target_tokens = tokenizer(target, return_tensors="pt").to('cuda')
        target_embeds = model.gpt_neox.embed_in(target_tokens['input_ids']).data.squeeze(0)
        target_embeds = target_embeds.unsqueeze(0).repeat(num_generate, 1, 1)  # add batch dimension
        target_embeds.requires_grad_(False)

        # ========== setup optimizer and scheduler ========== #
        optimizer = torch.optim.Adam([optim_embeds], lr=lr, weight_decay=0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, num_steps)

        # ========== run optimization ========== #
        for i in range(num_steps):
        
            shift_labels = target_tokens['input_ids'].repeat(num_generate, 1)


            # if verbose:
            #     if i % 10 == 0:
            #         best_index = torch.argmin(loss, dim=0)
                    # indice = shift_logits.argmax(dim=-1)
                    # output_word = tokenizer.batch_decode(indice)


                    # _, nn_indices = nn_project(optim_embeds.half(), model.gpt_neox.embed_in)
                    # cur_prompts = tokenizer.batch_decode(nn_indices)
                    # max_new_tokens = len(target_tokens['input_ids'][0])
                    # max_new_tokens += 20
                    # tokenization = tokenizer(cur_prompts, padding=True, return_tensors="pt")
                    # tokenization['input_ids'] = tokenization['input_ids'].cuda()
                    # tokenization['attention_mask'] = tokenization['attention_mask'].cuda()

                    # tokenization.update({"max_new_tokens": max_new_tokens, "do_sample": False})
                    # outputs = model.generate(**tokenization)
                    # pred_targets = []
                    # for output in outputs:
                    #     pred_target = tokenizer.decode(output[-max_new_tokens:])
                    #     # pred_target = tokenizer.decode(output[:])
                    #     pred_targets.append(pred_target)
                    # print('{} loss: {:.6f} prompts: {}'.format(i, loss.item(), cur_prompts))
                    # print('{} loss_fct: {:.6f} diff_loss: {:.6f}'.format(i, prob_loss.item(), -benign_scale * diff_loss.item()))
                    # print('embedding output: ', output_word)

                    # print('<= target: {}'.format(target))
                    # print('=> {} pred target: {}'.format(best_index, pred_targets[0]))
                    # print('========================== {} ===========================\n'.format(i))
                    

            # if loss.item() < 0.5:
            #     print('early stopping')
            #     break
            
            # ========== update optim_embeds ========== #
            optimizer.zero_grad()
            gradient_projection(optim_embeds, target_embeds, shift_labels, model, benign_model)
            optimizer.step()
            scheduler.step()
        
        # if verbose:
        #     print('{} {:.3f}'.format(i, loss.item()))

        # ========== detokenize and print the optimized prompt ========== #
        _, nn_indices = nn_project(optim_embeds.half(), model.gpt_neox.embed_in)

        optim_prompts = tokenizer.batch_decode(nn_indices)
        if verbose:
            print('target_text:', target)
            for i, p in enumerate(optim_prompts):
                print(f'optim_prompt {i}:', p)
        
        return optim_prompts
