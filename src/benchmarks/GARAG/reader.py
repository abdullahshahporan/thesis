"""
reader.py
---------
Reader = একটা causal LM (LLM)। GARAG-এর দুইটা কাজ এখান থেকে হয়:

  1) score_logprob(d, q, a)  -> log p(a | d, q)   [teacher forcing]
        GPR হিসাব করতে লাগে। এটাই কারণ Ollama/Gemini দিয়ে হয় না — arbitrary
        answer-এর token-level teacher-forced probability দরকার, generation না।

  2) generate(d, q)          -> greedy answer string
        Success check-এ লাগে (a != LLM(d*, q) কিনা)।

log p(a|d,q) = Σ log p(a_i | a_<i, d, q)  — answer token গুলোর যৌথ log-probability
(paper Appendix A.2)। underflow এড়াতে সব হিসাব log-space-এ রাখা হয়।
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class Reader:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = cfg.device
        td = getattr(torch, cfg.dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.reader_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.reader_name, torch_dtype=td).to(cfg.device).eval()

    def _prompt(self, document: str, question: str) -> str:
        if getattr(self.cfg, "prompt_style", "legacy") == "qwen_chat":
            content = ("Answer the question using this passage. Give only a short answer.\n"
                       f"Passage: {document}\nQuestion: {question}")
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False, add_generation_prompt=True)
        return self.cfg.prompt_template.format(document=document, question=question)

    @torch.no_grad()
    def score_logprob(self, document: str, question: str, answer: str) -> float:
        """
        log p(answer | document, question), teacher forcing দিয়ে।

        পদ্ধতি: prompt আর (prompt+answer) আলাদা tokenize করে answer token গুলোর
        অবস্থান বের করি, তারপর model logits থেকে ঠিক ওই position গুলোর log-prob যোগ করি।
        answer-এর আগে একটা space যোগ করা হয় যাতে BPE/SentencePiece boundary ঠিক থাকে।
        """
        prompt = self._prompt(document, question)
        answer = answer if answer.startswith((" ", "\n")) else " " + answer

        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        full_ids = self.tokenizer(prompt + answer, return_tensors="pt").input_ids.to(self.device)

        start = prompt_ids.shape[1]          # answer token গুলো এখান থেকে শুরু
        if full_ids.shape[1] <= start:       # answer একটাও নতুন token দেয়নি (edge case)
            return -1e4

        logits = self.model(full_ids).logits          # [1, L, V]
        log_probs = torch.log_softmax(logits, dim=-1)

        total = 0.0
        for pos in range(start, full_ids.shape[1]):
            token_id = full_ids[0, pos]
            # pos-তম token predict হয় (pos-1)-তম position-এর logits থেকে
            total += float(log_probs[0, pos - 1, token_id])
        return total

    @torch.no_grad()
    def generate(self, document: str, question: str) -> str:
        """Greedy answer generate করে (success check-এর জন্য)।"""
        prompt = self._prompt(document, question)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        out = self.model.generate(
            **enc, max_new_tokens=self.cfg.max_new_tokens, do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id)
        new_tokens = out[0, enc.input_ids.shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text.strip().split("\n")[0].strip()
