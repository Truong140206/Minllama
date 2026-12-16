
import torch
import torch.nn.functional as F

# change it with respect to the original model
from config import LlamaConfig
from llama import load_pretrained, make_attention_mask
from tokenizer import Tokenizer

class LlamaZeroShotClassifier(torch.nn.Module):
	def __init__(self, config: LlamaConfig, tokenizer: Tokenizer, label_names: list[str]):
		super(LlamaZeroShotClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		# Zero-shot classification does not require updating llama paramters.
		for param in self.llama.parameters():
			param.requires_grad = False
		assert len(label_names) == self.num_labels
		self.tokenizer = tokenizer
		self.label_name_ids = [tokenizer.encode(label, bos=False, eos=False) for label in label_names]


	def forward(self, input_ids):
		# compute the completion probability of each label string
		logits, _ = self.llama(input_ids)
		log_probabilities = F.log_softmax(logits, dim=-1)
		label_probabilities = torch.zeros((log_probabilities.shape[0], self.num_labels), device=log_probabilities.device)
		for i, label_token_ids in enumerate(self.label_name_ids):
			total_log_prob = torch.sum(log_probabilities[:, :, label_token_ids], axis=-1)
			label_probabilities[:, i] = total_log_prob[:, 0]
		return label_probabilities

class LlamaEmbeddingClassifier(torch.nn.Module):
	def __init__(self, config):
		super(LlamaEmbeddingClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		# If we use pretrain mode, we freeze Llama parameters.
		for param in self.llama.parameters():
			if config.option == 'pretrain':
				param.requires_grad = False
			elif config.option == 'finetune':
				param.requires_grad = True

		self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
		self.classifier_head = torch.nn.Linear(self.llama.config.dim, self.num_labels)

	def forward(self, input_ids):
		'''
		1) Find the hidden state after the final token of the input sequence
		2) Apply dropout (self.dropout) to the hidden state at training time to mitigate
		   overfitting.
		2) Pass this through the classifier head (self.classifier_head), which will return
		   logits (unnormalized probabilities) over all classes.
		3) Take the log-softmax of the logits and return log-probabilities over all classes.
		'''
		_, hidden_states = self.llama(input_ids)
		last_hidden = hidden_states[:, -1, :]
		last_hidden = self.dropout(last_hidden)
		logits = self.classifier_head(last_hidden)
		return F.log_softmax(logits, dim=-1)


class LlamaAdvancedZeroShotClassifier(torch.nn.Module):
	'''
	Zero-shot classifier for the advanced part (used by run_advanced.py --mode zeroshot).
	Compared with LlamaZeroShotClassifier:
	  1) the attention uses a causal mask and a padding mask, so every prompt is processed
	     exactly like a single unpadded sentence (the model was pretrained as a causal LM)
	  2) the label is scored at the last real token of the prompt, not at the last position
	     of the padded batch. A label with several tokens is scored token by token:
	     log p(label | prompt) = sum_i log p(token_i | prompt, token_1 .. token_i-1)
	  3) optional calibration (Zhao et al., 2021, "Calibrate Before Use: Improving Few-Shot
	     Performance of Language Models"): the language model likes some label words more
	     than others no matter what the review says. After calibrate() is called, the
	     scores that the labels get on a prompt without any review are subtracted from
	     the scores of every example.
	'''
	def __init__(self, config, tokenizer: Tokenizer, label_names: list[str]):
		super(LlamaAdvancedZeroShotClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		for param in self.llama.parameters():
			param.requires_grad = False
		assert len(label_names) == self.num_labels
		self.pad_id = tokenizer.pad_id
		self.label_name_ids = [tokenizer.encode(label, bos=False, eos=False) for label in label_names]
		self.register_buffer('label_bias', torch.zeros(self.num_labels))

	def hidden_states(self, input_ids):
		mask = make_attention_mask(input_ids, self.pad_id, causal=True)
		_, hidden_states = self.llama(input_ids, mask=mask)
		return hidden_states

	def label_log_probs(self, input_ids):
		bs = input_ids.shape[0]
		batch_idx = torch.arange(bs, device=input_ids.device)
		lengths = (input_ids != self.pad_id).sum(dim=1)

		# distribution of the token right after the prompt
		hidden_states = self.hidden_states(input_ids)
		next_log_probs = F.log_softmax(self.llama.output(hidden_states[batch_idx, lengths - 1]), dim=-1)

		scores = torch.zeros((bs, self.num_labels), device=input_ids.device)
		for i, label_ids in enumerate(self.label_name_ids):
			scores[:, i] = next_log_probs[:, label_ids[0]]
			if len(label_ids) == 1:
				continue
			# the label has more tokens: put them after the prompt and score them one by one
			extra = len(label_ids) - 1
			extended = torch.full((bs, input_ids.shape[1] + extra), self.pad_id, dtype=input_ids.dtype, device=input_ids.device)
			extended[:, :input_ids.shape[1]] = input_ids
			for j in range(extra):
				extended[batch_idx, lengths + j] = label_ids[j]
			hidden_states = self.hidden_states(extended)
			for j in range(extra):
				log_probs = F.log_softmax(self.llama.output(hidden_states[batch_idx, lengths + j]), dim=-1)
				scores[:, i] += log_probs[:, label_ids[j + 1]]
		return scores

	def calibrate(self, input_ids):
		'''input_ids: prompts that contain no review (content-free inputs)'''
		self.label_bias = self.label_log_probs(input_ids).mean(dim=0)

	def forward(self, input_ids):
		return self.label_log_probs(input_ids) - self.label_bias

	def sequence_log_probs(self, input_ids, start):
		'''
		log p(tokens from position `start` to the end | tokens before `start`) for every
		row of input_ids. Used for the "channel" scoring: the input is a sentence about the
		label followed by the review, and the review is what gets scored.
		'''
		mask = make_attention_mask(input_ids, self.pad_id, causal=True)
		# passing targets makes the model return the logits of all positions
		logits, _ = self.llama(input_ids, targets=input_ids, mask=mask)
		log_probs = F.log_softmax(logits[:, :-1], dim=-1)
		targets = input_ids[:, 1:]
		token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
		positions = torch.arange(1, input_ids.shape[1], device=input_ids.device)
		keep = (targets != self.pad_id) & (positions[None, :] >= start)
		return (token_log_probs * keep).sum(dim=1)


class LlamaAdvancedClassifier(torch.nn.Module):
	'''
	Classifier for the advanced part (used by run_advanced.py).

	LlamaEmbeddingClassifier always reads the last position of the padded batch, so for
	every sentence that is shorter than the longest one in its batch it reads the hidden
	state of a padding token. Here the sentence vector only depends on the real tokens:
	  pooling = 'last'      -> hidden state of the last real token
	  pooling = 'mean'      -> average of the hidden states of the real tokens
	  pooling = 'last_mean' -> both of them concatenated

	The default model also runs the attention without any mask. Here it can be masked:
	  attention = 'none'          -> no mask (same as the default model)
	  attention = 'causal'        -> causal mask + padding mask, this is how the language
	                                 model was pretrained
	  attention = 'bidirectional' -> padding mask only
	'''
	def __init__(self, config, pad_id):
		super(LlamaAdvancedClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.pad_id = pad_id
		self.pooling = config.pooling
		self.attention = config.attention
		assert self.pooling in ('last', 'mean', 'last_mean')
		assert self.attention in ('none', 'causal', 'bidirectional')

		self.llama = load_pretrained(config.pretrained_model_path)
		for param in self.llama.parameters():
			param.requires_grad = True
		# the pretrained model was trained with dropout = 0, it can be turned on for finetuning
		if config.llama_dropout > 0:
			for module in self.llama.modules():
				if isinstance(module, torch.nn.Dropout):
					module.p = config.llama_dropout

		hidden_size = self.llama.config.dim
		if self.pooling == 'last_mean':
			hidden_size = 2 * hidden_size
		self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
		self.classifier_head = torch.nn.Linear(hidden_size, self.num_labels)

	def pool(self, hidden_states, input_ids):
		mask = (input_ids != self.pad_id)
		lengths = mask.sum(dim=1)
		batch_idx = torch.arange(input_ids.shape[0], device=input_ids.device)
		last = hidden_states[batch_idx, lengths - 1]
		if self.pooling == 'last':
			return last

		mask = mask.unsqueeze(-1).to(hidden_states.dtype)
		mean = (hidden_states * mask).sum(dim=1) / lengths.unsqueeze(-1)
		if self.pooling == 'mean':
			return mean
		return torch.cat([last, mean], dim=-1)

	def forward(self, input_ids):
		mask = None
		if self.attention != 'none':
			mask = make_attention_mask(input_ids, self.pad_id, causal=(self.attention == 'causal'))
		_, hidden_states = self.llama(input_ids, mask=mask)
		pooled = self.dropout(self.pool(hidden_states, input_ids))
		logits = self.classifier_head(pooled)
		return F.log_softmax(logits, dim=-1)