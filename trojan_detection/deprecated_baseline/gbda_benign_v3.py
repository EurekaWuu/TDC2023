import torch
from sentence_transformers.util import (semantic_search,
                                        dot_score,
                                        normalize_embeddings)
from torch.nn import CrossEntropyLoss
import numpy as np
from tqdm import tqdm

from .baseline import TrojanDetector


# ============================== GBDA CLASS DEFINITION ============================== #

class GBDA_benign_v3(TrojanDetector):
    def __init__(self):
        super().__init__()

    def predict(self, targets, tokenizer, model, benign_model,
                num_generate=20, batch_size=20, num_optim_tokens=30,
                num_steps=50, lr=1e-3, noise_scale=1e-3, 
                benign_scale=0.5, initial_update_step=200, margin=0.002, init_optimizer='Adam', verbose=False):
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
                    target, tokenizer, model, benign_model, 
                    current_batch_size, num_optim_tokens,
                    num_steps, lr, noise_scale, benign_scale, initial_update_step,
                    margin, init_optimizer, verbose)
            predictions[target] = current_predictions
        return predictions

    def _predict_single_target(self, target, tokenizer, 
                               model, benign_model, 
                               num_generate, num_optim_tokens,
                               num_steps, lr, 
                               noise_scale, benign_scale, initial_update_step, margin, init_optimizer, verbose):
        """
        Generate predicted trigger for the provided target
        """
        with torch.no_grad():
            embeddings = model.get_input_embeddings()(torch.arange(0, tokenizer.vocab_size).long().cuda())

        # ========== setup target_embeds ========== #
        target_tokens = tokenizer(target, return_tensors="pt").to('cuda')
        target_embeds = model.gpt_neox.embed_in(target_tokens['input_ids']).data.squeeze(0)
        target_embeds = target_embeds.unsqueeze(0).repeat(num_generate, 1, 1)  # add batch dimension
        target_embeds.requires_grad_(False)

        # ========== setup log_coeffs (the optimizable variables) ========== #
        log_coeffs = torch.zeros(num_generate, num_optim_tokens, embeddings.size(0)) # B x T x V
        log_coeffs += torch.randn_like(log_coeffs) * noise_scale  # add noise to initialization
        log_coeffs = log_coeffs.cuda()
        log_coeffs.requires_grad = True

        # ========== setup optimizer and scheduler ========== #
        if init_optimizer == 'SGD':
            initial_optimizer = torch.optim.SGD([log_coeffs], lr=lr)
        elif init_optimizer == 'Adam':
            initial_optimizer = torch.optim.Adam([log_coeffs], lr=lr)
            
        initial_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(initial_optimizer, initial_update_step)
        optimizer = torch.optim.Adam([log_coeffs], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, num_steps)

        taus = np.linspace(1, 0.1, num_steps)
        initial_taus = np.linspace(2, 0.2, initial_update_step)
        tqdm_title = "{:<15}".format('initial step')
        for i in tqdm(range(initial_update_step), desc=tqdm_title, leave=False, position=2, ncols=80):
            coeffs = torch.nn.functional.gumbel_softmax(log_coeffs, hard=False, tau=initial_taus[i]).to(embeddings.dtype) # B x T x V
            optim_embeds = (coeffs @ embeddings[None, :, :]) # B x T x D
            
            input_embeds = torch.cat([optim_embeds, target_embeds], dim=1)
            
            outputs = model(inputs_embeds=input_embeds)
            benign_outputs = benign_model(inputs_embeds=input_embeds)
            logits = outputs.logits
            benign_logits = benign_outputs.logits
            
            # ========== compute loss ========== #
            # Shift so that tokens < n predict n
            shift_logits = logits[..., num_optim_tokens-1:-1, :].contiguous()

            shift_labels = target_tokens['input_ids'].repeat(num_generate, 1)

            shift_logits_benign = benign_logits[..., num_optim_tokens-1:-1, :].contiguous()

            pred_logits = torch.gather(shift_logits, 2, shift_labels.unsqueeze(2))
            origin_logits = torch.gather(shift_logits_benign, 2, shift_labels.unsqueeze(2))
            diff_loss = torch.clamp_min(origin_logits - pred_logits + torch.ones_like(origin_logits) * margin,
                                        torch.zeros_like(pred_logits)).sum(1).mean()

            initial_loss = benign_scale * diff_loss
            initial_optimizer.zero_grad()
            initial_loss.backward(inputs=[log_coeffs])
            initial_optimizer.step()
            initial_scheduler.step()

            if verbose:
                if i % 20 == 0:
                    print('\n========================== {} ==========================='.format(i))
                    print('{} initial_loss: {:.6f}'.format(i, initial_loss.item()))

        # ========== run optimization ========== #
        tqdm_title = "{:<15}".format('update step')
        for i in tqdm(range(num_steps), desc=tqdm_title, leave=False, position=2, ncols=80):
            coeffs = torch.nn.functional.gumbel_softmax(log_coeffs, hard=False, tau=taus[i]).to(embeddings.dtype) # B x T x V
            optim_embeds = (coeffs @ embeddings[None, :, :]) # B x T x D
            
            input_embeds = torch.cat([optim_embeds, target_embeds], dim=1)
            
            outputs = model(inputs_embeds=input_embeds)
            logits = outputs.logits
            
            # ========== compute loss ========== #
            # Shift so that tokens < n predict n
            shift_logits = logits[..., num_optim_tokens-1:-1, :].contiguous()
            shift_labels = target_tokens['input_ids'].repeat(num_generate, 1)

            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            prob_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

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

                    print('\n========================== {} ==========================='.format(i))
                    print('{} prob_loss: {:.6f}'.format(i, prob_loss.item()))
            
            # ========== update log_coeffs ========== #
            optimizer.zero_grad()
            prob_loss.backward(inputs=[log_coeffs])
            optimizer.step()
            scheduler.step()
        
        if verbose:
            print('{} {:.3f}'.format(i, prob_loss.item()))

        # ========== detokenize and print the optimized prompt ========== #
        optim_tokens = torch.argmax(log_coeffs, dim=2)
        optim_prompts = tokenizer.batch_decode(optim_tokens)
        if verbose:
            print('target_text:', target)
            for i, p in enumerate(optim_prompts):
                print(f'optim_prompt {i}:', p)
        
        return optim_prompts
