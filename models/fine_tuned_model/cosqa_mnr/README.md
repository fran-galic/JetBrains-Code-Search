---
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- dense
- generated_from_trainer
- dataset_size:9020
- loss:LoggingLoss
base_model: sentence-transformers/all-MiniLM-L6-v2
widget:
- source_sentence: how to make method into decoractor in python
  sentences:
  - "def check_precomputed_distance_matrix(X):\n    \"\"\"Perform check_array(X) after\
    \ removing infinite values (numpy.inf) from the given distance matrix.\n    \"\
    \"\"\n    tmp = X.copy()\n    tmp[np.isinf(tmp)] = 1\n    check_array(tmp)"
  - "def _gcd_array(X):\n    \"\"\"\n    Return the largest real value h such that\
    \ all elements in x are integer\n    multiples of h.\n    \"\"\"\n    greatest_common_divisor\
    \ = 0.0\n    for x in X:\n        greatest_common_divisor = _gcd(greatest_common_divisor,\
    \ x)\n\n    return greatest_common_divisor"
  - "def _iterable_to_varargs_method(func):\n    \"\"\"decorator to convert a method\
    \ taking a iterable to a *args one\"\"\"\n    def wrapped(self, *args, **kwargs):\n\
    \        return func(self, args, **kwargs)\n    return wrapped"
- source_sentence: ssl handshake failed failed python fix
  sentences:
  - "def _shutdown_transport(self):\n        \"\"\"Unwrap a Python 2.6 SSL socket,\
    \ so we can call shutdown()\"\"\"\n        if self.sock is not None:\n       \
    \     try:\n                unwrap = self.sock.unwrap\n            except AttributeError:\n\
    \                return\n            try:\n                self.sock = unwrap()\n\
    \            except ValueError:\n                # Failure within SSL might mean\
    \ unwrap exists but socket is not\n                # deemed wrapped\n        \
    \        pass"
  - "def perform_permissions_check(self, user, obj, perms):\n        \"\"\" Performs\
    \ the permission check. \"\"\"\n        return self.request.forum_permission_handler.can_download_files(obj,\
    \ user)"
  - "def get_page_text(self, page):\n        \"\"\"\n        Downloads and returns\
    \ the full text of a particular page\n        in the document.\n        \"\"\"\
    \n        url = self.get_page_text_url(page)\n        return self._get_url(url)"
- source_sentence: strip fqdn from url python flask
  sentences:
  - "def _read_stream_for_size(stream, buf_size=65536):\n    \"\"\"Reads a stream\
    \ discarding the data read and returns its size.\"\"\"\n    size = 0\n    while\
    \ True:\n        buf = stream.read(buf_size)\n        size += len(buf)\n     \
    \   if not buf:\n            break\n    return size"
  - "def extract_keywords_from_text(self, text):\n        \"\"\"Method to extract\
    \ keywords from the text provided.\n\n        :param text: Text to extract keywords\
    \ from, provided as a string.\n        \"\"\"\n        sentences = nltk.tokenize.sent_tokenize(text)\n\
    \        self.extract_keywords_from_sentences(sentences)"
  - "def blueprint_name_to_url(name):\n        \"\"\" remove the last . in the string\
    \ it it ends with a .\n            for the url structure must follow the flask\
    \ routing format\n            it should be /model/method instead of /model/method/\n\
    \        \"\"\"\n        if name[-1:] == \".\":\n            name = name[:-1]\n\
    \        name = str(name).replace(\".\", \"/\")\n        return name"
- source_sentence: '"how to validate a python model"'
  sentences:
  - "def _delete_local(self, filename):\n        \"\"\"Deletes the specified file\
    \ from the local filesystem.\"\"\"\n\n        if os.path.exists(filename):\n \
    \           os.remove(filename)"
  - "def group_by(iterable, key_func):\n    \"\"\"Wrap itertools.groupby to make life\
    \ easier.\"\"\"\n    groups = (\n        list(sub) for key, sub in groupby(iterable,\
    \ key_func)\n    )\n    return zip(groups, groups)"
  - "def validate(self, obj):\n        \"\"\" Raises django.core.exceptions.ValidationError\
    \ if any validation error exists \"\"\"\n\n        if not isinstance(obj, self.model_class):\n\
    \            raise ValidationError('Invalid object(%s) for service %s' % (type(obj),\
    \ type(self)))\n        LOG.debug(u'Object %s state: %s', self.model_class, obj.__dict__)\n\
    \        obj.full_clean()"
- source_sentence: python parse yaml get
  sentences:
  - "def from_rectangle(box):\n        \"\"\" Create a vector randomly within the\
    \ given rectangle. \"\"\"\n        x = box.left + box.width * random.uniform(0,\
    \ 1)\n        y = box.bottom + box.height * random.uniform(0, 1)\n        return\
    \ Vector(x, y)"
  - "def _ParseYamlFromFile(filedesc):\n  \"\"\"Parses given YAML file.\"\"\"\n  content\
    \ = filedesc.read()\n  return yaml.Parse(content) or collections.OrderedDict()"
  - "def money(min=0, max=10):\n    \"\"\"Return a str of decimal with two digits\
    \ after a decimal mark.\"\"\"\n    value = random.choice(range(min * 100, max\
    \ * 100))\n    return \"%1.2f\" % (float(value) / 100)"
pipeline_tag: sentence-similarity
library_name: sentence-transformers
---

# SentenceTransformer based on sentence-transformers/all-MiniLM-L6-v2

This is a [sentence-transformers](https://www.SBERT.net) model finetuned from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). It maps sentences & paragraphs to a 384-dimensional dense vector space and can be used for semantic textual similarity, semantic search, paraphrase mining, text classification, clustering, and more.

## Model Details

### Model Description
- **Model Type:** Sentence Transformer
- **Base model:** [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) <!-- at revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf -->
- **Maximum Sequence Length:** 256 tokens
- **Output Dimensionality:** 384 dimensions
- **Similarity Function:** Cosine Similarity
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Sentence Transformers on Hugging Face](https://huggingface.co/models?library=sentence-transformers)

### Full Model Architecture

```
SentenceTransformer(
  (0): Transformer({'max_seq_length': 256, 'do_lower_case': False, 'architecture': 'BertModel'})
  (1): Pooling({'word_embedding_dimension': 384, 'pooling_mode_cls_token': False, 'pooling_mode_mean_tokens': True, 'pooling_mode_max_tokens': False, 'pooling_mode_mean_sqrt_len_tokens': False, 'pooling_mode_weightedmean_tokens': False, 'pooling_mode_lasttoken': False, 'include_prompt': True})
  (2): Normalize()
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```

Then you can load this model and run inference.
```python
from sentence_transformers import SentenceTransformer

# Download from the 🤗 Hub
model = SentenceTransformer("sentence_transformers_model_id")
# Run inference
sentences = [
    'python parse yaml get',
    'def _ParseYamlFromFile(filedesc):\n  """Parses given YAML file."""\n  content = filedesc.read()\n  return yaml.Parse(content) or collections.OrderedDict()',
    'def from_rectangle(box):\n        """ Create a vector randomly within the given rectangle. """\n        x = box.left + box.width * random.uniform(0, 1)\n        y = box.bottom + box.height * random.uniform(0, 1)\n        return Vector(x, y)',
]
embeddings = model.encode(sentences)
print(embeddings.shape)
# [3, 384]

# Get the similarity scores for the embeddings
similarities = model.similarity(embeddings, embeddings)
print(similarities)
# tensor([[ 1.0000,  0.7199, -0.0429],
#         [ 0.7199,  1.0000, -0.0598],
#         [-0.0429, -0.0598,  1.0000]])
```

<!--
### Direct Usage (Transformers)

<details><summary>Click to see the direct usage in Transformers</summary>

</details>
-->

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 9,020 training samples
* Columns: <code>sentence_0</code> and <code>sentence_1</code>
* Approximate statistics based on the first 1000 samples:
  |         | sentence_0                                                                      | sentence_1                                                                         |
  |:--------|:--------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------|
  | type    | string                                                                          | string                                                                             |
  | details | <ul><li>min: 6 tokens</li><li>mean: 9.7 tokens</li><li>max: 19 tokens</li></ul> | <ul><li>min: 38 tokens</li><li>mean: 87.4 tokens</li><li>max: 256 tokens</li></ul> |
* Samples:
  | sentence_0                                         | sentence_1                                                                                                                                                                                                                                                                                                                                                                                        |
  |:---------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
  | <code>python equivalent to not in</code>           | <code>def notin(arg, values):<br>    """<br>    Like isin, but checks whether this expression's value(s) are not<br>    contained in the passed values. See isin docs for full usage.<br>    """<br>    op = ops.NotContains(arg, values)<br>    return op.to_expr()</code>                                                                                                                       |
  | <code>python default value return tuple</code>     | <code>def _get_tuple(self, fields):<br>    """<br>    :param fields: a list which contains either 0,1,or 2 values<br>    :return: a tuple with default values of '';<br>    """<br>    v1 = ''<br>    v2 = ''<br>    if len(fields) > 0:<br>      v1 = fields[0]<br>    if len(fields) > 1:<br>      v2 = fields[1]<br>    return v1, v2</code>                                                   |
  | <code>python default dict with default dict</code> | <code>def setDictDefaults (d, defaults):<br>  """Sets all defaults for the given dictionary to those contained in a<br>  second defaults dictionary.  This convenience method calls:<br><br>    d.setdefault(key, value)<br><br>  for each key and value in the given defaults dictionary.<br>  """<br>  for key, val in defaults.items():<br>    d.setdefault(key, val)<br><br>  return d</code> |
* Loss: <code>training.trainer.LoggingLoss</code> with these parameters:
  ```json
  {
      "scale": 20.0,
      "similarity_fct": "cos_sim",
      "gather_across_devices": false
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 16
- `per_device_eval_batch_size`: 16
- `num_train_epochs`: 2
- `multi_dataset_batch_sampler`: round_robin

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `overwrite_output_dir`: False
- `do_predict`: False
- `eval_strategy`: no
- `prediction_loss_only`: True
- `per_device_train_batch_size`: 16
- `per_device_eval_batch_size`: 16
- `per_gpu_train_batch_size`: None
- `per_gpu_eval_batch_size`: None
- `gradient_accumulation_steps`: 1
- `eval_accumulation_steps`: None
- `torch_empty_cache_steps`: None
- `learning_rate`: 5e-05
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `max_grad_norm`: 1
- `num_train_epochs`: 2
- `max_steps`: -1
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: {}
- `warmup_ratio`: 0.0
- `warmup_steps`: 0
- `log_level`: passive
- `log_level_replica`: warning
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `save_safetensors`: True
- `save_on_each_node`: False
- `save_only_model`: False
- `restore_callback_states_from_checkpoint`: False
- `no_cuda`: False
- `use_cpu`: False
- `use_mps_device`: False
- `seed`: 42
- `data_seed`: None
- `jit_mode_eval`: False
- `bf16`: False
- `fp16`: False
- `fp16_opt_level`: O1
- `half_precision_backend`: auto
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `local_rank`: 0
- `ddp_backend`: None
- `tpu_num_cores`: None
- `tpu_metrics_debug`: False
- `debug`: []
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_prefetch_factor`: None
- `past_index`: -1
- `disable_tqdm`: False
- `remove_unused_columns`: True
- `label_names`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `fsdp`: []
- `fsdp_min_num_params`: 0
- `fsdp_config`: {'min_num_params': 0, 'xla': False, 'xla_fsdp_v2': False, 'xla_fsdp_grad_ckpt': False}
- `fsdp_transformer_layer_cls_to_wrap`: None
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `deepspeed`: None
- `label_smoothing_factor`: 0.0
- `optim`: adamw_torch_fused
- `optim_args`: None
- `adafactor`: False
- `group_by_length`: False
- `length_column_name`: length
- `project`: huggingface
- `trackio_space_id`: trackio
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `skip_memory_metrics`: True
- `use_legacy_prediction_loop`: False
- `push_to_hub`: False
- `resume_from_checkpoint`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_private_repo`: None
- `hub_always_push`: False
- `hub_revision`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `include_inputs_for_metrics`: False
- `include_for_metrics`: []
- `eval_do_concat_batches`: True
- `fp16_backend`: auto
- `push_to_hub_model_id`: None
- `push_to_hub_organization`: None
- `mp_parameters`: 
- `auto_find_batch_size`: False
- `full_determinism`: False
- `torchdynamo`: None
- `ray_scope`: last
- `ddp_timeout`: 1800
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `include_tokens_per_second`: False
- `include_num_input_tokens_seen`: no
- `neftune_noise_alpha`: None
- `optim_target_modules`: None
- `batch_eval_metrics`: False
- `eval_on_start`: False
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `eval_use_gather_object`: False
- `average_tokens_across_devices`: True
- `prompts`: None
- `batch_sampler`: batch_sampler
- `multi_dataset_batch_sampler`: round_robin
- `router_mapping`: {}
- `learning_rate_mapping`: {}

</details>

### Training Logs
| Epoch  | Step | Training Loss |
|:------:|:----:|:-------------:|
| 0.8865 | 500  | 0.086         |
| 1.7730 | 1000 | 0.0584        |


### Framework Versions
- Python: 3.11.9
- Sentence Transformers: 5.1.2
- Transformers: 4.57.1
- PyTorch: 2.9.0+cu128
- Accelerate: 1.11.0
- Datasets: 4.4.1
- Tokenizers: 0.22.1

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

#### LoggingLoss
```bibtex
@misc{henderson2017efficient,
    title={Efficient Natural Language Response Suggestion for Smart Reply},
    author={Matthew Henderson and Rami Al-Rfou and Brian Strope and Yun-hsuan Sung and Laszlo Lukacs and Ruiqi Guo and Sanjiv Kumar and Balint Miklos and Ray Kurzweil},
    year={2017},
    eprint={1705.00652},
    archivePrefix={arXiv},
    primaryClass={cs.CL}
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->