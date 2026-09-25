from torch.utils.data import Dataset
from tqdm import tqdm

SYSTEM_PROMPT = (
    "You are a helpful math assistant. You MUST reason inside a single "
    "<think>...</think> block before answering. Inside the block, think "
    "step by step but stay concise"
    "stop thinking as soon as you have a solution. Put the final result in \\boxed{}."
)
def preprocess_data(data, input_template=None, input_key="input", label_key=None, apply_chat_template=None) -> str:
    if apply_chat_template:
        chat = data[input_key]
        if isinstance(chat, str):
            chat = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": chat},
            ]
        try:
            prompt = apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            prompt = apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    else:
        prompt = data[input_key]
        if input_template:
            prompt = input_template.format(prompt)

    # for Reinforced Fine-tuning
    label = "" if label_key is None else data[label_key]
    return prompt, label


class PromptDataset(Dataset):
    """
    Dataset for PPO model

    Args:
        dataset: dataset for PPO model
        tokenizer: tokenizer for PPO model
        max_length: max length of input
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        strategy,
        input_template=None,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.tokenizer = tokenizer

        # chat_template
        self.input_template = input_template
        input_key = getattr(self.strategy.args, "input_key", None)
        label_key = getattr(self.strategy.args, "label_key", None)
        apply_chat_template = getattr(self.strategy.args, "apply_chat_template", False)

        if apply_chat_template:
            apply_chat_template = self.tokenizer.apply_chat_template

        self.prompts = []
        self.labels = []
        self.datasources = []
        for data in tqdm(dataset, desc="Preprocessing data", disable=not self.strategy.is_rank_0()):
            prompt, label = preprocess_data(data, input_template, input_key, label_key, apply_chat_template)
            self.prompts.append(prompt)
            self.labels.append(label)
            self.datasources.append(data.get("datasource", "default"))

    def __len__(self):
        length = len(self.prompts)
        return length

    def __getitem__(self, idx):
        return self.datasources[idx], self.prompts[idx], self.labels[idx]

    def collate_fn(self, item_list):
        datasources = []
        prompts = []
        labels = []
        for datasource, prompt, label in item_list:
            datasources.append(datasource)
            prompts.append(prompt)
            labels.append(label)

        return datasources, prompts, labels
