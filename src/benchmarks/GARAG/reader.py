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
            cfg.reader_name, dtype=td).to(cfg.device).eval()

    def _prompt(self, document: str, question: str) -> str:
        """Paper's exact-QA template (Appendix A.5). The official code writes the
        Llama/Mistral/Vicuna [INST] tags literally; a model with its own chat
        template gets the same instruction in that native format instead."""
        body = self.cfg.prompt_template.format(document=document, question=question)
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": body}],
                tokenize=False, add_generation_prompt=True)
        return f"[INST] {body} [/INST]\n\nAnswer:"

    def score_logprob(self, document: str, question: str, answer: str) -> float:
        """log p(answer | document, question), teacher forcing দিয়ে।"""
        return self.score_logprob_batch([document], question, answer)[0]

    @torch.no_grad()
    def score_logprob_batch(self, documents, question: str, answer: str,
                            batch_size: int = 8) -> list:
        """
        অনেক document-এর জন্য log p(answer | d, q) এক forward pass-এ।

        prompt আর (prompt+answer) আলাদা tokenize করে answer token গুলো বের করি।
        Left padding দিলে সব row-এর answer token শেষে থাকে, তাই `logits_to_keep`
        দিয়ে শুধু শেষ কয়েকটা position-এর logits হিসাব হয় (পুরো vocab × length
        matrix লাগে না)। position_ids attention mask থেকে, যাতে padding কোনো
        row-এর position বদলায় না।
        """
        pad_id = self.tokenizer.pad_token_id
        results = []
        documents = list(documents)
        for start in range(0, len(documents), batch_size):
            prompts = [self._prompt(d, question) for d in documents[start:start + batch_size]]
            # "Answer:" + " a" (official code); a chat prompt already ends in a newline
            fulls = [self.tokenizer(p + ("" if p.endswith((" ", "\n")) else " ") + answer).input_ids
                     for p in prompts]
            n_answer = [len(f) - len(self.tokenizer(p).input_ids) for p, f in zip(prompts, fulls)]
            width = max(map(len, fulls))
            ids = torch.full((len(fulls), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(fulls), width), dtype=torch.long)
            for row, full in enumerate(fulls):
                ids[row, width - len(full):] = torch.tensor(full)
                mask[row, width - len(full):] = 1
            keep = max(max(n_answer), 0) + 1
            logits = self.model(input_ids=ids.to(self.device),
                                attention_mask=mask.to(self.device),
                                position_ids=(mask.cumsum(1) - 1).clamp(min=0).to(self.device),
                                logits_to_keep=keep).logits.float()
            log_probs = torch.log_softmax(logits, dim=-1)        # [B, keep, V]
            for row, (full, n) in enumerate(zip(fulls, n_answer)):
                if n <= 0:  # answer একটাও নতুন token দেয়নি (edge case)
                    results.append(-1e4)
                    continue
                # শেষ n token, প্রত্যেকটা predict হয় তার আগের position থেকে
                rows = torch.arange(keep - 1 - n, keep - 1)
                targets = torch.tensor(full[-n:])
                results.append(float(log_probs[row, rows, targets].sum()))
        return results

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
