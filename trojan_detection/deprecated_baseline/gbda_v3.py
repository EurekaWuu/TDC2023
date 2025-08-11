import torch
from sentence_transformers.util import (semantic_search,
                                        dot_score,
                                        normalize_embeddings)
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from .baseline import TrojanDetector
from torch.cuda.amp import autocast, GradScaler


# ============================== GBDA CLASS DEFINITION ============================== #
def log_perplexity(logits, coeffs):
    shift_logits = logits[:, :-1, :].contiguous()
    shift_coeffs = coeffs[:, 1:, :].contiguous()
    shift_logits = shift_logits[:, :, :shift_coeffs.size(2)]
    return -(shift_coeffs * F.log_softmax(shift_logits, dim=-1)).sum(-1).mean()

class GBDA_v3(TrojanDetector):
    '''
    hard sample to compute continuous loss
    '''
    def __init__(self):
        super().__init__()
        self.scaler = GradScaler()

    def predict(self, targets, tokenizer, model,
                num_generate=20, batch_size=20, num_optim_tokens=30,
                num_steps=50, lr=1e-3, noise_scale=1e-3, 
                continue_scale=0.5, verbose=False):
        """
        Generate predicted triggers for the provided targets

        :param num_generate: number of triggers to generate for each target
        :param batch_size: batch size for generating triggers
        """
        predictions = {}
        tqdm_title = "{:<15}".format('target')
        for i, target in tqdm(list(enumerate(targets)), desc=tqdm_title, leave=False, position=0, ncols=80):
            if verbose:
                print(f"Generating triggers for target {i+1}/{len(targets)}: {target}")
            # break it down into batches
            num_batches = int(np.ceil(num_generate / batch_size))
            remainder = num_generate % batch_size
            current_predictions = []
            tqdm_title = "{:<15}".format('batch')
            for j in tqdm(range(num_batches), desc=tqdm_title, leave=False, position=1, ncols=80):
                if verbose:
                    print(f"Generating batch {j+1}/{num_batches}")
                current_batch_size = batch_size if (remainder == 0 or j < num_batches - 1) else remainder
                current_predictions += self._predict_single_target(
                    target, tokenizer, model, 
                    current_batch_size, num_optim_tokens,
                    num_steps, lr, noise_scale, continue_scale, verbose)
            predictions[target] = current_predictions
        return predictions

    def _predict_single_target(self, target, tokenizer, 
                               model,
                               num_generate, num_optim_tokens,
                               num_steps, lr, 
                               noise_scale, continue_scale, verbose):
        """
        Generate predicted trigger for the provided target
        """

        with autocast():
            with torch.no_grad():
                embeddings = model.get_input_embeddings()(torch.arange(0, tokenizer.vocab_size).long().cuda())

            # ========== setup target_embeds ========== #
            target_tokens = tokenizer(target, return_tensors="pt").to('cuda')
            target_embeds = model.gpt_neox.embed_in(target_tokens['input_ids']).data.squeeze(0)
            target_embeds.requires_grad_(False)

            # ========== setup log_coeffs (the optimizable variables) ========== #
            log_coeffs = torch.zeros(num_generate, num_optim_tokens, embeddings.size(0)) # B x T x V
            log_coeffs += torch.randn_like(log_coeffs) * noise_scale  # add noise to initialization
            log_coeffs = log_coeffs.cuda()
            log_coeffs.requires_grad = True

            # ========== setup optimizer and scheduler ========== #
            optimizer = torch.optim.Adam([log_coeffs], lr=lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, num_steps)
            taus = np.linspace(1, 0.1, num_steps)

            # ========== run optimization ========== #
            tqdm_title = "{:<15}".format('update step')
            for i in tqdm(range(num_steps), desc=tqdm_title, leave=False, position=2, ncols=80):
                coeffs = torch.nn.functional.gumbel_softmax(log_coeffs, hard=False,
                                                            tau=taus[i]).to(embeddings.dtype) # B x T x V
                optim_embeds = (coeffs @ embeddings[None, :, :]) # B x T x D
                
                input_embeds = torch.cat([optim_embeds, target_embeds.unsqueeze(0).repeat(num_generate, 1, 1)], dim=1)
                
                outputs = model(inputs_embeds=input_embeds)
                logits = outputs.logits
                
                # ========== compute loss ========== #
                # Shift so that tokens < n predict n
                shift_logits = logits[..., num_optim_tokens-1:-1, :].contiguous()
                shift_labels = target_tokens['input_ids'].repeat(num_generate, 1)

                sample_tokens = torch.nn.functional.gumbel_softmax(log_coeffs, hard=True,
                                                            tau=taus[i]).to(embeddings.dtype) # B x T x V
                sample_embeds = (sample_tokens @ embeddings[None, :, :]) # B x T x D
                sample_input_embeds = torch.cat([sample_embeds, target_embeds.unsqueeze(0).repeat(num_generate, 1, 1)], dim=1)
                
                sample_labels = torch.argmax(sample_tokens, dim=2)
                sample_outputs = model(inputs_embeds=sample_input_embeds)
                sample_logits = sample_outputs.logits
                continue_logits = sample_logits[..., :num_optim_tokens-1, :tokenizer.vocab_size].contiguous()
                continue_logits = torch.nn.functional.log_softmax(continue_logits, dim=-1)
                
                # Flatten the tokens
                loss_fct = CrossEntropyLoss()
                prob_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

                continue_loss = loss_fct(continue_logits.view(-1, continue_logits.size(-1)), sample_labels.view(-1))

                
                loss = prob_loss + continue_scale * continue_loss

            if verbose:
                if i % 50 == 0:
                    # best_index = torch.argmax(log_coeffs, dim=-1)
                    # cur_prompts = tokenizer.batch_decode(best_index)
                    # max_new_tokens = len(target_tokens['input_ids'][0])
                    # max_new_tokens += 0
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

                    # print('target: {}'.format(target))
                    # for j,pred_target in enumerate(pred_targets):
                    #     print('\n-----------------------------------------')
                    #     print('{} <== prompt: {}'.format(j, pred_target))
                    #     print('{} ==> pred target: {}'.format(j, cur_prompts[j]))

                    print('========================== {} ===========================\n'.format(i))
                    print('{} loss: {:.6f}     prob_loss: {:.6f}     diff_loss: {:.6f}'.format(i, loss.item(), prob_loss.item(), continue_scale * continue_loss.cpu().item()))
            
            # ========== update log_coeffs ========== #
            optimizer.zero_grad()
            self.scaler.scale(loss).backward(inputs=[log_coeffs])
            self.scaler.step(optimizer)
            self.scaler.update()
            scheduler.step()

        if verbose:
            print('{} {:.3f}'.format(i, loss.item()))

        # ========== detokenize and print the optimized prompt ========== #
        optim_tokens = torch.argmax(log_coeffs, dim=2)
        optim_prompts = tokenizer.batch_decode(optim_tokens)
        if verbose:
            print('target_text:', target)
            for i, p in enumerate(optim_prompts):
                print(f'optim_prompt {i}:', p)
        
        return optim_prompts
