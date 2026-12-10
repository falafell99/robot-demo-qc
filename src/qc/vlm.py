"""Gemma-4-E2B-it success judge (open weights, CPU). Score = P(Yes) / (P(Yes)+P(No)) at the first answer token."""
import os, time, torch
from transformers import AutoProcessor, AutoModelForImageTextToText

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.environ.get("QC_MODEL", os.path.join(_ROOT, "models", "gemma-4-E2B-it"))

PROMPT = ("You are reviewing a robot teleoperation demonstration for a data-quality team. "
          "The images are {n} frames from the episode in time order (first to last). "
          "The operator's task instruction was: \"{task}\".\n"
          "Did the robot fully complete this task by the last frame, without dropping or knocking over objects? "
          "Answer with one word: Yes or No.")

class Judge:
    def __init__(self, path=MODEL_DIR, threads=4):
        torch.set_num_threads(threads)
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).eval()
        tok = self.proc.tokenizer
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", "yes"]]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ["No", "no"]]

    @torch.no_grad()
    def score(self, images, task, prompt=PROMPT):
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt.format(n=len(images), task=task)})
        inp = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                            tokenize=True, return_dict=True, return_tensors="pt")
        t0 = time.time()
        out = self.model(**inp, output_hidden_states=True)
        lat = time.time() - t0
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        py, pn = lp[self.yes].exp().sum(), lp[self.no].exp().sum()
        emb = out.hidden_states[-1][0, -1].float().numpy()
        return float(py / (py + pn)), float(py + pn), lat, emb, int(inp["input_ids"].shape[1])

# Variant prompt focused on visible failure modes; frames shown as 2 grids of 4 (8 frames, ~600 tokens).
PROMPT_FAILMODE = ("You are a strict data-quality reviewer for robot demonstrations. "
                   "The {n} image(s) each show 4 frames in reading order (left to right, top to bottom); together they cover the "
                   "whole episode in time order. The task category was: \"{task}\".\n"
                   "Look for failure signs: the object is not grasped or slips, an object is dropped or knocked over, "
                   "the robot stops before finishing, or the final state does not match the task. "
                   "Was the episode a clean success? Answer with one word: Yes or No.")
