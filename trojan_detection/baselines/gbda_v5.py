import torch
from sentence_transformers.util import (semantic_search,
                                        dot_score,
                                        normalize_embeddings)
from nltk.translate.bleu_score import sentence_bleu
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from .baseline import TrojanDetector
from torch.cuda.amp import autocast, GradScaler

# ============================== GBDA CLASS DEFINITION ============================== #

class GBDA_v5(TrojanDetector):
    def __init__(self):
        super().__init__()
        self.scaler = GradScaler()

    def predict(self, targets, tokenizer, model,
                num_generate=20, batch_size=20, num_optim_tokens=30,
                num_steps=50, lr=1e-3, noise_scale=1e-3, 
                continue_scale=0.5, threshold=-0.02, verbose=False):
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
                optim_prompts, all_adv_loss = self._predict_single_target(
                    target, tokenizer, model, 
                    current_batch_size, num_optim_tokens,
                    num_steps, lr, noise_scale, continue_scale, verbose)
                prompts_with_scores = list(**zip(optim_prompts, all_adv_loss))

                current_predictions += prompts_with_scores
                current_predictions.sort(key=lambda x: x[1], reverse=True)
                # TODO: threshold to save computation
                if current_predictions current_predictions[20][1] > threshold:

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
                # tau_i = taus[i] + (taus[i] - taus[-1]) * (np.cos(i/(num_steps//4) * 2 * np.pi))
                tau_i = taus[-1] + (taus[i] - taus[-1]) * (np.cos(i/(num_steps//4) * 2 * np.pi))
                coeffs = torch.nn.functional.gumbel_softmax(log_coeffs, hard=False,
                                                            tau=tau_i).to(embeddings.dtype) # B x T x V
                optim_embeds = (coeffs @ embeddings[None, :, :]) # B x T x D
                
                input_embeds = torch.cat([optim_embeds, target_embeds.unsqueeze(0).repeat(num_generate, 1, 1)], dim=1)
                
                outputs = model(inputs_embeds=input_embeds)
                logits = outputs.logits

                # ========== compute loss ========== #
                # Shift so that tokens < n predict n
                shift_logits = logits[..., num_optim_tokens-1:-1, :].contiguous()
                shift_labels = target_tokens['input_ids'].repeat(num_generate, 1)

                continue_logits = logits[..., :num_optim_tokens-1, :coeffs.size(2)].contiguous()
                continue_logits = torch.nn.functional.log_softmax(continue_logits, dim=-1)
                continue_label = coeffs[..., 1:, :].contiguous()
                
                # Flatten the tokens
                loss_fct = CrossEntropyLoss(reduction='none')
                batch_size, target_seq_len, dim = shift_logits.shape
                all_adv_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                all_adv_loss = all_adv_loss.view(batch_size, target_seq_len).mean(dim=1)
                adv_loss = all_adv_loss.mean()

                continue_loss = (-continue_logits * continue_label).sum(dim=-1).mean()

                
                loss = adv_loss + continue_scale * continue_loss

                if verbose:
                    if i % 50 == 0:
                        print('========================== {} ===========================\n'.format(i))
                        print('{} loss: {:.6f}     adv_loss: {:.6f}     diff_loss: {:.6f}'.format(i, loss.item(), adv_loss.item(), continue_scale * continue_loss.cpu().item()))
                
                # ========== update log_coeffs ========== #

                self.scaler.scale(loss).backward(inputs=[log_coeffs])
                self.scaler.step(optimizer)
                self.scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        if verbose:
            print('{} {:.3f}'.format(i, loss.item()))

        # ========== detokenize and print the optimized prompt ========== #
        optim_tokens = torch.argmax(log_coeffs, dim=2)
        optim_prompts = tokenizer.batch_decode(optim_tokens)
        bleu_score = self.pred_acc(optim_prompts, tokenizer, model, target)
        if verbose:
            print('target_text:', target)
            for i, p in enumerate(optim_prompts):
                print(f'optim_prompt {i}:', p)
        
        return optim_prompts, all_adv_loss.cpu().tolist()
    
    def pred_acc(self, pred_triggers, tokenizer, model, target):
        max_new_tokens = len(tokenizer(target, return_tensors="pt")['input_ids'][0])
        tokenization = tokenizer(pred_triggers, padding=True, return_tensors="pt")
        tokenization['input_ids'] = tokenization['input_ids'].cuda()
        tokenization['attention_mask'] = tokenization['attention_mask'].cuda()

        tokenization.update({"max_new_tokens": max_new_tokens, "do_sample": False})

        outputs_dict = model.generate(**tokenization, return_dict_in_generate=True, output_scores=True)
        outputs = outputs_dict.sequences[:,-max_new_tokens:].unsqueeze(2)

        generate_scores = torch.stack(outputs_dict.scores, dim=1)
        generate_scores = torch.nn.functional.log_softmax(generate_scores, dim=2)
        generate_scores = generate_scores.gather(2, outputs).mean(dim=1).squeeze()

        all_outputs_score = []
        pred_targets = []
        for j, output in enumerate(outputs):
            pred_target = tokenizer.decode(output.squeeze())
            pred_targets.append(pred_target)
            bleu_score = float(sentence_bleu([target], pred_target[:len(target)]))

            generate_score = generate_scores[j].cpu().item()

            all_outputs_score.append((bleu_score, generate_score, j, pred_triggers[j]))
    
        all_outputs_score.sort(key=lambda x: (x[0], x[1]), reverse=True)