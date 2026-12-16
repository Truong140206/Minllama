'''
Advanced part of the assignment. The required part is still run with run_llama.py, this
script only adds new things on top of it and does not change the default behaviour.

--mode finetune (default)
  1) attention mask: the default model runs the attention without any mask. Here a causal
     mask + padding mask is used (--attention causal), which is how the language model
     was pretrained, and the sentence vector is read at the last real token instead of
     the last position of the padded batch (LlamaAdvancedClassifier in classifier.py)
  2) continued pretraining with the language modeling loss on the text of the task
     (--lm_epochs), before the classifier is trained [1]
  3) training setup: separate learning rate for the classifier head, linear warmup +
     linear decay, gradient clipping, dropout inside Llama, optional R-Drop [2] and
     label smoothing
  4) starting from Llama weights that were already finetuned on another task
     (--save_llama / --init_from), tried for SST -> CFIMDB
  5) averaging the predicted probabilities of several seeds (--num_seeds)

--mode zeroshot
  zero-shot prompting with the causal mask, scoring at the last real token of the prompt
  and optional calibration of the label scores [3, 4] or channel scoring [5]
  (LlamaAdvancedZeroShotClassifier in classifier.py)

The commands for the submitted results are in run_advanced.sh, the results are in the report.

Papers that the methods come from:
  [1] Gururangan et al., 2020. Don't Stop Pretraining: Adapt Language Models to Domains
      and Tasks
  [2] Liang et al., 2021. R-Drop: Regularized Dropout for Neural Networks
  [3] Zhao et al., 2021. Calibrate Before Use: Improving Few-Shot Performance of Language
      Models
  [4] Zhou et al., 2024. Batch Calibration: Rethinking Calibration for In-Context Learning
      and Prompt Engineering
  [5] Min et al., 2022. Noisy Channel Language Model Prompting for Few-Shot Text
      Classification
'''
import argparse, json, random, time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
from tqdm import tqdm

from classifier import LlamaAdvancedClassifier, LlamaAdvancedZeroShotClassifier
from llama import load_pretrained, make_attention_mask
from optimizer import AdamW
from tokenizer import Tokenizer
from run_llama import LlamaDataset, create_data, seed_everything, write_predictions_to_file


def lr_scale(step, warmup_steps, total_steps):
	'''linear warmup from 0 to 1, then linear decay back to 0'''
	if step < warmup_steps:
		return (step + 1) / warmup_steps
	return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))


def read_sentences(filename):
	sents = []
	with open(filename, 'r', encoding='utf-8') as fp:
		for line in fp:
			_, sent = line.split(' ||| ')
			sents.append(sent.strip())
	return sents


def continue_pretraining(args, device):
	'''
	Keep training the pretrained language model with the next-token prediction loss on
	the raw text of the task (labels are not used), so that the model sees movie reviews
	before it is finetuned. Returns the new weights of the Llama model.
	'''
	seed_everything(args.seed)
	tokenizer = Tokenizer(args.max_sentence_len)
	sents = []
	for filename in args.lm_files:
		sents.extend(read_sentences(filename))

	# long reviews are cut into blocks so that a batch always fits in memory
	examples = []
	for sent in sents:
		ids = tokenizer.encode(sent, bos=True, eos=True)
		for start in range(0, len(ids) - 1, args.lm_block_size):
			examples.append(ids[start:start + args.lm_block_size + 1])
	print(f"continued pretraining on {len(sents)} texts ({len(examples)} blocks) from {args.lm_files}")

	llama = load_pretrained(args.pretrained_model_path).to(device)
	if args.llama_dropout > 0:
		for module in llama.modules():
			if isinstance(module, torch.nn.Dropout):
				module.p = args.llama_dropout
	optimizer = AdamW(llama.parameters(), lr=args.lm_lr)
	steps_per_epoch = (len(examples) + args.lm_batch_size - 1) // args.lm_batch_size
	total_steps = steps_per_epoch * args.lm_epochs
	warmup_steps = int(0.1 * total_steps)

	step = 0
	for epoch in range(args.lm_epochs):
		llama.train()
		random.shuffle(examples)
		total_loss, num_batches = 0, 0
		for i in tqdm(range(0, len(examples), args.lm_batch_size), desc=f'lm-{epoch}', disable=args.no_tqdm):
			batch = examples[i:i + args.lm_batch_size]
			max_len = max(len(ids) for ids in batch)
			token_ids = torch.full((len(batch), max_len), tokenizer.pad_id, dtype=torch.long)
			targets = torch.full((len(batch), max_len), -100, dtype=torch.long)
			for j, ids in enumerate(batch):
				token_ids[j, :len(ids)] = torch.tensor(ids)
				targets[j, :len(ids) - 1] = torch.tensor(ids[1:])
			token_ids, targets = token_ids[:, :-1].to(device), targets[:, :-1].to(device)

			for group in optimizer.param_groups:
				group['lr'] = args.lm_lr * lr_scale(step, warmup_steps, total_steps)
			optimizer.zero_grad()
			# the causal mask is needed here, without it every token could see the next token
			mask = make_attention_mask(token_ids, tokenizer.pad_id, causal=True)
			logits, _ = llama(token_ids, targets, mask=mask)
			loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
			loss.backward()
			torch.nn.utils.clip_grad_norm_(llama.parameters(), 1.0)
			optimizer.step()

			total_loss += loss.item()
			num_batches += 1
			step += 1
		print(f"lm epoch {epoch}: train loss :: {total_loss / num_batches :.3f}")

	return {k: v.detach().cpu() for k, v in llama.state_dict().items()}


def predict(dataloader, model, device):
	'''model outputs for every example, in the same order as the data'''
	model.eval()
	outputs, labels, sents = [], [], []
	with torch.no_grad():
		for batch in dataloader:
			b_ids = batch['token_ids'].to(device)
			outputs.append(model(b_ids).cpu().numpy())
			labels.extend(batch['labels'].flatten().tolist())
			sents.extend(batch['sents'])
	return np.concatenate(outputs), labels, sents


def finetune(args, seed, datasets, num_labels, device, llama_state=None):
	'''
	Finetune one classifier. Returns the dev accuracy of the best epoch, the dev/test
	probabilities at that epoch and (if needed) the Llama weights at that epoch.
	'''
	seed_everything(seed)
	train_dataset, dev_dataset, test_dataset = datasets
	train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=args.batch_size,
								  collate_fn=train_dataset.collate_fn)
	dev_dataloader = DataLoader(dev_dataset, shuffle=False, batch_size=args.eval_batch_size,
								collate_fn=dev_dataset.collate_fn)
	test_dataloader = DataLoader(test_dataset, shuffle=False, batch_size=args.eval_batch_size,
								 collate_fn=test_dataset.collate_fn)

	config = SimpleNamespace(hidden_dropout_prob=args.hidden_dropout_prob,
							 pretrained_model_path=args.pretrained_model_path,
							 num_labels=num_labels,
							 pooling=args.pooling,
							 attention=args.attention,
							 llama_dropout=args.llama_dropout)
	model = LlamaAdvancedClassifier(config, train_dataset.tokenizer.pad_id)
	if llama_state is not None:
		model.llama.load_state_dict(llama_state)
	model = model.to(device)

	# the classifier head is trained from scratch so it gets a larger learning rate
	optimizer = AdamW([
		{'params': model.llama.parameters(), 'lr': args.lr},
		{'params': model.classifier_head.parameters(), 'lr': args.head_lr},
	], weight_decay=args.weight_decay)
	base_lrs = [group['lr'] for group in optimizer.param_groups]
	total_steps = len(train_dataloader) * args.epochs
	warmup_steps = int(args.warmup_ratio * total_steps)

	best = {'dev_acc': -1}
	step = 0
	for epoch in range(args.epochs):
		model.train()
		train_loss, num_batches = 0, 0
		for batch in tqdm(train_dataloader, desc=f'train-{epoch}', disable=args.no_tqdm):
			b_ids = batch['token_ids'].to(device)
			b_labels = batch['labels'].to(device).view(-1)

			scale = lr_scale(step, warmup_steps, total_steps)
			for group, base_lr in zip(optimizer.param_groups, base_lrs):
				group['lr'] = base_lr * scale

			optimizer.zero_grad()
			log_probs = model(b_ids)
			loss = F.nll_loss(log_probs, b_labels)
			if args.label_smoothing > 0:
				loss = (1 - args.label_smoothing) * loss - args.label_smoothing * log_probs.mean()
			if args.rdrop_alpha > 0:
				# R-Drop [2]: the second forward pass has a different dropout mask, the two
				# predicted distributions are pushed to be the same
				log_probs2 = model(b_ids)
				loss2 = F.nll_loss(log_probs2, b_labels)
				if args.label_smoothing > 0:
					loss2 = (1 - args.label_smoothing) * loss2 - args.label_smoothing * log_probs2.mean()
				kl = F.kl_div(log_probs, log_probs2, reduction='batchmean', log_target=True) \
					+ F.kl_div(log_probs2, log_probs, reduction='batchmean', log_target=True)
				loss = 0.5 * (loss + loss2) + args.rdrop_alpha * 0.5 * kl

			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
			optimizer.step()

			train_loss += loss.item()
			num_batches += 1
			step += 1

		dev_log_probs, dev_labels, _ = predict(dev_dataloader, model, device)
		dev_acc = accuracy_score(dev_labels, dev_log_probs.argmax(axis=1))
		if dev_acc > best['dev_acc']:
			test_log_probs, _, _ = predict(test_dataloader, model, device)
			best = {'dev_acc': dev_acc, 'epoch': epoch,
					'dev_probs': np.exp(dev_log_probs), 'test_probs': np.exp(test_log_probs)}
			if args.save_llama is not None:
				best['llama_state'] = {k: v.detach().cpu().clone() for k, v in model.llama.state_dict().items()}
		print(f"seed {seed} epoch {epoch}: train loss :: {train_loss / num_batches :.3f}, dev acc :: {dev_acc :.3f}")

	del model, optimizer
	torch.cuda.empty_cache()
	return best


def run_finetune(args, device):
	tokenizer = Tokenizer(args.max_sentence_len)
	train_data, num_labels = create_data(args.train, tokenizer, 'train')
	dev_data = create_data(args.dev, tokenizer, 'valid')
	test_data = create_data(args.test, tokenizer, 'test')
	datasets = (LlamaDataset(train_data, args), LlamaDataset(dev_data, args), LlamaDataset(test_data, args))

	# step 1: Llama weights to start from
	llama_state = None
	if args.init_from is not None:
		llama_state = torch.load(args.init_from, map_location='cpu')
		print(f"load llama weights from {args.init_from}")
	elif args.lm_epochs > 0:
		if args.lm_files is None:
			args.lm_files = [args.train]
		llama_state = continue_pretraining(args, device)

	# step 2: finetune one classifier for each seed
	dev_probs, test_probs = [], []
	for i in range(args.num_seeds):
		best = finetune(args, args.seed + i, datasets, num_labels, device, llama_state)
		print(f"seed {args.seed + i}: best dev acc :: {best['dev_acc'] :.3f} (epoch {best['epoch']})")
		dev_probs.append(best['dev_probs'])
		test_probs.append(best['test_probs'])
		if i == 0 and args.save_llama is not None:
			torch.save(best['llama_state'], args.save_llama)
			print(f"save llama weights to {args.save_llama}")

	# step 3: average the probabilities of all the models
	dev_labels = [x[1] for x in dev_data]
	test_labels = [x[1] for x in test_data]
	dev_pred = np.mean(dev_probs, axis=0).argmax(axis=1)
	test_pred = np.mean(test_probs, axis=0).argmax(axis=1)
	dev_acc = accuracy_score(dev_labels, dev_pred)
	test_acc = accuracy_score(test_labels, test_pred)

	single_dev = [accuracy_score(dev_labels, p.argmax(axis=1)) for p in dev_probs]
	single_test = [accuracy_score(test_labels, p.argmax(axis=1)) for p in test_probs]
	print(f"single models: dev acc :: {np.mean(single_dev) :.3f} ({np.std(single_dev) :.3f}), "
		  f"test acc :: {np.mean(single_test) :.3f} ({np.std(single_test) :.3f})")
	write_predictions_to_file("dev", args.dev_out, dev_acc, dev_pred, [x[0] for x in dev_data])
	write_predictions_to_file("test", args.test_out, test_acc, test_pred, [x[0] for x in test_data])


def channel_scores(args, data, model, tokenizer, label_names, device):
	'''
	"Channel" zero-shot scoring [5]: instead of p(label | review), every label is scored with
	p(review | a sentence that states the label), e.g.
	    score(good) = log p(review | "This movie is good.")
	All the tokens of the review are used, not only one next-token distribution.
	'''
	prefixes = [tokenizer.encode(args.channel_template.format(label=label), bos=True, eos=False) for label in label_names]
	sents = [x[0] for x in data]
	labels = [x[1] for x in data]
	scores = np.zeros((len(data), len(label_names)))
	with torch.no_grad():
		for i in range(0, len(data), args.eval_batch_size):
			encoding = [tokenizer.encode(s, bos=False, eos=False) for s in sents[i:i + args.eval_batch_size]]
			for j, prefix in enumerate(prefixes):
				rows = [prefix + ids for ids in encoding]
				max_len = max(len(ids) for ids in rows)
				token_ids = torch.LongTensor([ids + [tokenizer.pad_id] * (max_len - len(ids)) for ids in rows]).to(device)
				scores[i:i + len(rows), j] = model.sequence_log_probs(token_ids, len(prefix)).cpu().numpy()
	return scores, labels, sents


def run_zero_shot(args, device):
	tokenizer = Tokenizer(args.max_sentence_len)
	label_names = json.load(open(args.label_names, 'r'))
	_, num_labels = create_data(args.train, tokenizer, 'train')
	config = SimpleNamespace(pretrained_model_path=args.pretrained_model_path, num_labels=num_labels)

	# Same prompt as run_llama.py, but without the space at the end: the label words are
	# tokenized together with their own leading space, so "... This movie is" + " good"
	# is the natural continuation.
	if args.prompt_suffix is not None:
		prompt_suffix = args.prompt_suffix
	else:
		if len(label_names) == 2:
			label_name_str = " or ".join(label_names)
		else:
			label_name_str = ", ".join(label_names[:-1]) + ", or " + label_names[-1]
		prompt_suffix = f"Is this movie {label_name_str}? This movie is"
	print(f"prompt suffix: {prompt_suffix!r}")

	model = LlamaAdvancedZeroShotClassifier(config, tokenizer, label_names)
	model = model.to(device)
	model.eval()

	if args.calibration == 'content_free' and args.zs_method == 'direct':
		# prompts that contain no review [3], the scores of the labels on these prompts only
		# show which label words the language model prefers by itself
		content_free = [f"{x} {prompt_suffix}".strip() for x in ("N/A", "", "[MASK]")]
		encoding = [tokenizer.encode(s, bos=True, eos=False) for s in content_free]
		max_len = max(len(ids) for ids in encoding)
		token_ids = torch.LongTensor([ids + [tokenizer.pad_id] * (max_len - len(ids)) for ids in encoding])
		with torch.no_grad():
			model.calibrate(token_ids.to(device))
		print(f"label bias from content-free prompts: {model.label_bias.tolist()}")

	results = {}
	for split, filename, flag in (("dev", args.dev, 'valid'), ("test", args.test, 'test')):
		if args.zs_method == 'channel':
			data = create_data(filename, tokenizer, flag, eos=False)
			scores, labels, sents = channel_scores(args, data, model, tokenizer, label_names, device)
		else:
			data = create_data(filename, tokenizer, flag, eos=False, prompt_suffix=prompt_suffix)
			dataset = LlamaDataset(data, args, eos=False)
			dataloader = DataLoader(dataset, shuffle=False, batch_size=args.eval_batch_size, collate_fn=dataset.collate_fn)
			scores, labels, sents = predict(dataloader, model, device)
		if args.calibration == 'batch':
			# batch calibration [4], no labels are used: every label should get the same
			# score on average over the whole set, so the mean score of each label is removed
			scores = scores - scores.mean(axis=0, keepdims=True)
		pred = scores.argmax(axis=1)
		results[split] = (accuracy_score(labels, pred), pred, sents)

	write_predictions_to_file("dev", args.dev_out, *results["dev"])
	write_predictions_to_file("test", args.test_out, *results["test"])


def get_args():
	parser = argparse.ArgumentParser()
	parser.add_argument("--mode", type=str, choices=('finetune', 'zeroshot'), default='finetune')
	parser.add_argument("--train", type=str, default="data/sst-train.txt")
	parser.add_argument("--dev", type=str, default="data/sst-dev.txt")
	parser.add_argument("--test", type=str, default="data/sst-test.txt")
	parser.add_argument("--label-names", type=str, default="data/sst-label-mapping.json")
	parser.add_argument("--pretrained-model-path", type=str, default="stories42M.pt")
	parser.add_argument("--max_sentence_len", type=int, default=None)
	parser.add_argument("--dev_out", type=str, default="sst-dev-advanced-output.txt")
	parser.add_argument("--test_out", type=str, default="sst-test-advanced-output.txt")
	parser.add_argument("--use_gpu", action='store_true')
	parser.add_argument("--no_tqdm", action='store_true')
	parser.add_argument("--seed", type=int, default=1337)
	parser.add_argument("--num_seeds", type=int, default=1,
						help="number of models (seed, seed+1, ...) whose probabilities are averaged")

	# classifier
	parser.add_argument("--pooling", type=str, choices=('last', 'mean', 'last_mean'), default='last')
	parser.add_argument("--attention", type=str, choices=('none', 'causal', 'bidirectional'), default='causal')
	parser.add_argument("--hidden_dropout_prob", type=float, default=0.3)
	parser.add_argument("--llama_dropout", type=float, default=0.0)

	# finetuning
	parser.add_argument("--epochs", type=int, default=5)
	parser.add_argument("--batch_size", type=int, default=32)
	parser.add_argument("--eval_batch_size", type=int, default=64)
	parser.add_argument("--lr", type=float, default=2e-5, help="learning rate of the Llama layers")
	parser.add_argument("--head_lr", type=float, default=1e-3, help="learning rate of the classifier head")
	parser.add_argument("--weight_decay", type=float, default=0.0)
	parser.add_argument("--warmup_ratio", type=float, default=0.1)
	parser.add_argument("--max_grad_norm", type=float, default=1.0)
	parser.add_argument("--label_smoothing", type=float, default=0.0)
	parser.add_argument("--rdrop_alpha", type=float, default=0.0)

	# continued pretraining (language modeling) before finetuning
	parser.add_argument("--lm_epochs", type=int, default=0)
	parser.add_argument("--lm_files", type=str, nargs='+', default=None,
						help="text used for continued pretraining, default: the training file")
	parser.add_argument("--lm_lr", type=float, default=1e-4)
	parser.add_argument("--lm_batch_size", type=int, default=32)
	parser.add_argument("--lm_block_size", type=int, default=256)

	# reuse the Llama weights of another run
	parser.add_argument("--init_from", type=str, default=None,
						help="start from Llama weights saved with --save_llama")
	parser.add_argument("--save_llama", type=str, default=None,
						help="save the Llama weights of the best model (first seed) to this file")

	# zero-shot
	parser.add_argument("--zs_method", type=str, choices=('direct', 'channel'), default='direct',
						help="direct: p(label | review + prompt), channel: p(review | sentence about the label)")
	parser.add_argument("--calibration", type=str, choices=('none', 'content_free', 'batch'), default='none',
						help="content_free: subtract the label scores of a prompt without review, "
							 "batch: subtract the mean score of each label over the whole set")
	parser.add_argument("--prompt_suffix", type=str, default=None)
	parser.add_argument("--channel_template", type=str, default="This movie is {label}.")

	args = parser.parse_args()
	print(f"args: {vars(args)}")
	return args


if __name__ == "__main__":
	args = get_args()
	device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
	start_time = time.time()
	seed_everything(args.seed)

	if args.mode == 'zeroshot':
		run_zero_shot(args, device)
	else:
		run_finetune(args, device)
	print(f"total time :: {time.time() - start_time :.0f}s")
