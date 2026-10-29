from pathlib import Path
import torch
from .config import DATASETS
from .data_loader import fixture_width
from .io_utils import ROOT, canonical_hash, model_hash, seed_all

FIXTURE_WORDS=["[PAD]","[UNK]","[CLS]","[SEP]","[MASK]","this","movie","is","good","bad",".","review","number"]

def load_model(config):
    from transformers import BertConfig,BertForSequenceClassification,BertTokenizerFast,AutoTokenizer,AutoModelForSequenceClassification
    seed_all(config["seed"])
    device=config["device"]
    if device=="auto":device="cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is visible; no implicit CPU fallback")
    if config["backend"]=="fixture":
        vocab=FIXTURE_WORDS+[str(i) for i in range(fixture_width(config)*5)]
        vocab_dir=ROOT/"cache/fixture"/canonical_hash(vocab)[:16]
        vocab_dir.mkdir(parents=True,exist_ok=True)
        vocab_file=vocab_dir/"vocab.txt"
        if not vocab_file.exists():vocab_file.write_text("\n".join(vocab)+"\n")
        tokenizer=BertTokenizerFast(vocab_file=str(vocab_file),do_lower_case=True)
        cfg=BertConfig(vocab_size=len(vocab),hidden_size=32,num_hidden_layers=2,num_attention_heads=4,
                       intermediate_size=64,max_position_embeddings=max(64,config["max_length"]+2),
                       hidden_dropout_prob=0.0,attention_probs_dropout_prob=0.0,num_labels=2,
                       id2label={0:"NEGATIVE",1:"POSITIVE"},label2id={"NEGATIVE":0,"POSITIVE":1})
        cfg._attn_implementation="eager"
        model=BertForSequenceClassification(cfg)
        checkpoint="synthetic-random-tiny-bert"
        revision=f"fixture-v1-seed-{config['seed']}"
        mapping={0:0,1:1}
    else:
        checkpoint=config["checkpoint"]
        tokenizer=AutoTokenizer.from_pretrained(checkpoint,revision=config["revision"],cache_dir=str(ROOT/"cache/huggingface/hub"))
        model=AutoModelForSequenceClassification.from_pretrained(checkpoint,revision=config["revision"],
            attn_implementation="eager",torch_dtype=torch.float32,cache_dir=str(ROOT/"cache/huggingface/hub"))
        revision=getattr(model.config,"_commit_hash",None) or "local-checkpoint-content-addressed"
        explicit=config["class_to_dataset_label"]
        if explicit is not None:
            mapping={int(k):int(v) for k,v in explicit.items()}
        else:
            labels={int(k):str(v).lower() for k,v in model.config.id2label.items()}
            if set(labels.values())=={"negative","positive"}:
                mapping={k:0 if v=="negative" else 1 for k,v in labels.items()}
            elif checkpoint in [DATASETS['sst2']['checkpoint'],DATASETS['imdb']['checkpoint']]:
                mapping={0:0,1:1}
            else:
                raise ValueError("Custom checkpoint needs class_to_dataset_label, unless id2label explicitly states NEGATIVE/POSITIVE")
        if set(mapping)!={0,1} or set(mapping.values())!={0,1}:
            raise ValueError("Class mapping must be a binary bijection")
    if model.config.model_type!="bert" or model.config.num_labels!=2:
        raise ValueError("This implementation supports binary BERT sequence classifiers only")
    if any(not 0<=layer<model.config.num_hidden_layers for layer in config["sae_layers"]):
        raise ValueError(f"sae_layers exceed actual model layers ({model.config.num_hidden_layers})")
    model=model.to(device).eval().requires_grad_(False)
    metadata={"checkpoint":checkpoint,"resolved_revision":revision,"requested_revision":config["revision"],
              "model_type":model.config.model_type,"layers":model.config.num_hidden_layers,
              "hidden_size":model.config.hidden_size,"num_attention_heads":model.config.num_attention_heads,
              "id2label":model.config.id2label,"class_to_dataset_label":mapping,"device":device,
              "weights_sha256":model_hash(model),"tokenizer":tokenizer.__class__.__name__,
              "vocabulary_sha256":canonical_hash(tokenizer.get_vocab()),
              "special_token_ids":{k:getattr(tokenizer,k) for k in ['cls_token_id','sep_token_id','pad_token_id','unk_token_id']},
              "fixture":config["backend"]=="fixture"}
    metadata['model_fingerprint']=canonical_hash(metadata | {"device":None})
    return model,tokenizer,metadata

def encode(tokenizer,text,config,device,training=False):
    batch=tokenizer(text,return_tensors="pt",truncation=training or config['length_policy']=='truncate',
                    max_length=config['max_length'],padding=isinstance(text,list),return_token_type_ids=False)
    if not training and batch['input_ids'].shape[1]>config['max_length']:
        raise ValueError("Sample exceeds configured max_length under skip policy")
    return {k:v.to(device) for k,v in batch.items()}

def eligible_rows(rows,tokenizer,config):
    good=[];skipped=[]
    for row in rows:
        n=len(tokenizer.encode(row['text'],add_special_tokens=True))
        if n>config['max_length'] and config['length_policy']=='skip':
            skipped.append({"sample_id":row['sample_id'],"original_tokens":n})
        else:
            good.append(row)
    if not good:raise ValueError("No eligible samples remain under the recorded length policy")
    return good,skipped

def probabilities(model,batch):
    with torch.no_grad():return model(**batch).logits.softmax(-1)


class LengthLimitedTokenizer:
    """Apply one explicit truncation policy to every evaluation tokenization.

    This delegates vocabulary, special tokens and all other operations to the
    original tokenizer; it never decodes/re-encodes or chunks input text.
    """
    def __init__(self, tokenizer, max_length):
        if max_length < 3:raise ValueError('Need room for content and boundary tokens')
        self.tokenizer=tokenizer
        self.max_length=int(max_length)

    def _options(self, kwargs):
        kwargs=dict(kwargs)
        kwargs['truncation']=True
        kwargs['max_length']=min(int(kwargs.get('max_length') or self.max_length),self.max_length)
        return kwargs

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **self._options(kwargs))

    def encode(self, *args, **kwargs):
        return self.tokenizer.encode(*args, **self._options(kwargs))

    def __getattr__(self, name):
        return getattr(self.tokenizer,name)
