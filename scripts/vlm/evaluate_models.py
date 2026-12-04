"""Validation-only checkpoint comparison; keeps base weights loaded between adapters."""
import argparse
import contextlib
import csv
import hashlib
import json
import os
import re
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(os.environ.get('LLAMAFACTORY_REPO', str(Path(__file__).resolve().parents[2] / 'third_party/LLaMA-Factory')))
sys.path.insert(0, str(REPO / 'src'))


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(text):
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return None
    if isinstance(value, dict) and set(value) == {'是否违规'} and value['是否违规'] in ['有违规', '无违规']:
        return value['是否违规']
    return None


def task(prompt):
    return re.search(r'完成([^\r\n。]+?)检测', prompt).group(1)


def counts(pairs):
    confusion = Counter(pairs)
    tp = confusion['有违规', '有违规']
    tn = confusion['无违规', '无违规']
    positives = sum(actual == '有违规' for actual, _ in pairs)
    negatives = len(pairs) - positives
    fp = confusion['无违规', '有违规']
    invalid = sum(pred is None for _, pred in pairs)
    by_label = {}
    for label in ['有违规', '无违规']:
        correct = confusion[label, label]
        support = sum(actual == label for actual, _ in pairs)
        predicted = sum(pred == label for _, pred in pairs)
        f1 = 2 * correct / (support + predicted) if support + predicted else 0
        by_label[label] = {'support': support, 'precision': correct / predicted if predicted else 0, 'recall': correct / support if support else None, 'f1': f1}
    return {'records': len(pairs), 'tp': tp, 'tn': tn, 'fp': fp, 'missed_violations_including_invalid': positives - tp, 'positives': positives, 'negatives': negatives, 'violation_recall': tp / positives if positives else None, 'false_positive_rate': fp / negatives if negatives else None, 'negative_error_rate': (negatives - tn) / negatives if negatives else None, 'invalid_json': invalid, 'accuracy': (tp + tn) / len(pairs), 'macro_f1': sum(row['f1'] for row in by_label.values()) / 2, 'per_label': by_label}


def score(truth, predictions):
    all_pairs, standard, hard = [], [], []
    per_task = defaultdict(list)
    per_task_source = defaultdict(lambda: defaultdict(list))
    errors = []
    assert len(truth) == len(predictions) and len(truth) in [1040, 1157]
    for number, (row, prediction) in enumerate(zip(truth, predictions), 1):
        assert prediction['index'] == number
        assert row['conversations'][0]['content'] == prediction['prompt']
        assert row['conversations'][1]['content'] == prediction['label']
        assert row['images'] == prediction['images']
        actual = parse(prediction['label'])
        predicted = parse(prediction['predict'])
        name = task(prediction['prompt'])
        source = 'hard' if Path(row['images'][0]).name.startswith('hard_') else 'standard'
        pair = (actual, predicted)
        all_pairs.append(pair)
        (hard if source == 'hard' else standard).append(pair)
        per_task[name].append(pair)
        per_task_source[name][source].append(pair)
        if actual != predicted:
            errors.append({'index': number, 'task': name, 'source': source, 'image': row['images'][0], 'expected': actual, 'predicted': predicted, 'raw_prediction': prediction['predict'], 'error_type': 'invalid_json' if predicted is None else ('false_positive' if actual == '无违规' else 'false_negative')})
    assert len(hard) == (240 if len(truth) == 1040 else 357) and len(standard) == 800
    return {'overall': counts(all_pairs), 'by_source': {'standard': counts(standard), 'hard': counts(hard)}, 'per_task': {name: counts(pairs) for name, pairs in sorted(per_task.items())}, 'per_task_by_source': {name: {source: counts(pairs) for source, pairs in sources.items()} for name, sources in sorted(per_task_source.items())}}, errors


def select(output, manifest, results):
    reference = results['checkpoint-615']
    comparison = []
    eligible = []
    for name, metrics in results.items():
        regressions = [task_name for task_name, values in metrics['per_task'].items() if values['tp'] < reference['per_task'][task_name]['tp']]
        ok = name.startswith('checkpoint-') and metrics['overall']['invalid_json'] == 0 and metrics['overall']['tp'] >= reference['overall']['tp'] and not regressions
        row = {'model': name, 'step': int(name.split('-')[-1]) if name.startswith('checkpoint-') else None, 'violation_recall': metrics['overall']['violation_recall'], 'missed_violations': metrics['overall']['missed_violations_including_invalid'], 'hard_false_positives': metrics['by_source']['hard']['fp'], 'hard_false_positive_rate': metrics['by_source']['hard']['false_positive_rate'], 'ordinary_false_positives': metrics['by_source']['standard']['fp'], 'ordinary_false_positive_rate': metrics['by_source']['standard']['false_positive_rate'], 'macro_f1': metrics['overall']['macro_f1'], 'invalid_json': metrics['overall']['invalid_json'], 'eligible': ok, 'recall_regression_tasks': regressions}
        comparison.append(row)
        if ok:
            worst_hard = max(v['hard']['fp'] for v in metrics['per_task_by_source'].values())
            eligible.append(((row['hard_false_positives'], worst_hard, row['ordinary_false_positives'], -row['macro_f1'], row['step']), row))
    winner = min(eligible, key=lambda pair: pair[0])[1] if eligible else None
    report = {'selection_rule': manifest['selection_rule'], 'selected_checkpoint': winner['model'] if winner else None, 'selected_adapter': str(Path(manifest['training']) / 'model' / winner['model']) if winner else None, 'reference_checkpoint': 'checkpoint-615', 'validation_only': True, 'test_set_used_for_selection': False, 'comparison': comparison, 'per_model': results, 'weights_not_modified_during_evaluation': True, 'validation_sha256': manifest['validation_sha256'], 'note': 'Validation hard negatives contain only normal labels. Recall preservation uses all 400 violation records and each task separately. Old adapter and base are references, not new-checkpoint candidates.'}
    write(output / 'selection_report.json', report)
    with (output / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    headings = ['模型', '违规召回率', '漏检/400', '普通误报/400', 'hard误报/240', '总体Macro-F1', '满足选择条件']
    lines = ['# 8B验证集checkpoint比较', '', '本次验证1040条：普通样本800条、困难负样本240条；690张独立图片。基座、旧LoRA与5个新checkpoint使用相同输入、提示词和推理设置。', '', '选择规则：各任务违规召回均不低于checkpoint-615、JSON输出全部合法；达标者优先hard误报最少，再比较最差任务hard误报、普通误报、Macro-F1，最后较早step。基座及旧LoRA仅作参照。', '', '| ' + ' | '.join(headings) + ' |', '|' + '|'.join(['---'] * len(headings)) + '|']
    for row in comparison:
        lines.append(f"|{row['model']}|{row['violation_recall']:.2%}|{row['missed_violations']}|{row['ordinary_false_positives']}|{row['hard_false_positives']}|{row['macro_f1']:.4f}|{'是' if row['eligible'] else '否'}|")
    lines += ['', '推荐：' + (winner['model'] if winner else '无checkpoint满足预先固定的条件，检查异常输出。'), '', '逐图错误明细位于各模型目录的errors.json及errors.csv。测试集不用于选择模型。', '', '训练过程1040条验证集loss只作为参考，推荐由上述验证行为指标决定。']
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    output = args.manifest.parent
    data = Path(manifest['dataset'])
    split = manifest['split']
    truth_path = data / (split + '.json')
    assert sha(truth_path) == manifest['split_hashes'][split]
    truth = json.loads(truth_path.read_text())
    status = {'state': 'initializing', 'pid': os.getpid(), 'model': None, 'completed': 0, 'total_per_model': len(truth), 'models_finished': 0, 'models_total': len(manifest['jobs']), 'started_unix': time.time()}
    write(output / 'status.json', status)
    try:
        import torch
        import transformers
        from llamafactory.chat import ChatModel
        from llamafactory.chat.hf_engine import HuggingfaceEngine
        from peft import PeftModel
        from transformers import set_seed

        set_seed(42)
        expected = manifest['gpu_uuids']
        assert torch.cuda.device_count() == len(expected) and len(expected) in [1, 2]
        for index, uuid in enumerate(expected):
            assert str(torch.cuda.get_device_properties(index).uuid).removeprefix('GPU-') == uuid.removeprefix('GPU-')
            assert torch.cuda.mem_get_info(index)[0] >= 40 * 1024**3
        config = dict(manifest['configuration'])
        status['state'] = 'loading_model'
        write(output / 'status.json', status)
        chat = ChatModel(config)
        engine = chat.engine
        # LLaMA-Factory merges adapters during ordinary inference. Wrap explicitly
        # so the same frozen base can disable/switch LoRA without weight merging.
        first_adapter = manifest['initial_adapter']
        for row in manifest['checkpoints']:
            assert sha(Path(row['path']) / 'adapter_model.safetensors') == row['adapter_sha256']
        model = PeftModel.from_pretrained(engine.model, next(row['path'] for row in manifest['checkpoints'] if row['name'] == first_adapter), is_trainable=False)
        engine.model = model
        assert isinstance(model, PeftModel)
        assert not any(str(device) in ['cpu', 'disk'] for device in getattr(model, 'hf_device_map', {}).values())
        # Transformers >=4.50 can replace global-default values (including
        # do_sample=False) with the model's sampling defaults. Lock both levels.
        model.generation_config.do_sample = False
        model.generation_config.num_beams = 1
        model.generation_config.temperature = 1.0
        model.generation_config.top_p = 1.0
        model.generation_config.top_k = 50
        metadata = {'python': sys.executable, 'torch': torch.__version__, 'transformers': transformers.__version__, 'device_map': {key: str(value) for key, value in getattr(model, 'hf_device_map', {}).items()}, 'configuration': config, 'base_weights_loaded_once': True, 'adapters_merged': False}
        names = {first_adapter: model.active_adapter}
        for row in manifest['checkpoints']:
            if row['name'] != first_adapter:
                adapter_name = row['name'].replace('-', '_')
                model.load_adapter(row['path'], adapter_name=adapter_name, is_trainable=False)
                names[row['name']] = adapter_name
        model.set_adapter(names[first_adapter])
        model.eval()

        status['state'] = 'preparing_inputs'
        write(output / 'status.json', status)
        prepared = []
        generation_config = None
        for number, row in enumerate(truth, 1):
            kwargs, length = HuggingfaceEngine._process_args(model, engine.tokenizer, engine.processor, engine.template, engine.generating_args, [{'role': 'user', 'content': row['conversations'][0]['content']}], images=[str(data / path) for path in row['images']], input_kwargs={'do_sample': False, 'num_beams': 1, 'max_new_tokens': 64})
            assert set(kwargs) == {'inputs', 'attention_mask', 'generation_config', 'pixel_values', 'image_grid_thw'}, 'Unexpected multimodal inputs.'
            if generation_config is None:
                generation_config = kwargs['generation_config']
            else:
                assert generation_config.to_dict() == kwargs['generation_config'].to_dict()
            prepared.append({key: value.detach().cpu() for key, value in kwargs.items() if key != 'generation_config'})
            if number % 100 == 0 or number == len(truth):
                status.update(completed=number, updated_unix=time.time())
                write(output / 'status.json', status)
        assert len(prepared) == len(truth)
        device = model.device

        @torch.inference_mode()
        def generate(indices):
            rows = [prepared[index] for index in indices]
            width = max(row['inputs'].shape[1] for row in rows)
            ids = torch.full((len(rows), width), engine.tokenizer.pad_token_id, dtype=torch.long, device=device)
            masks = torch.zeros_like(ids)
            for i, row in enumerate(rows):
                length = row['inputs'].shape[1]
                ids[i, -length:] = row['inputs'][0].to(device)
                masks[i, -length:] = 1
            kwargs = {'inputs': ids, 'attention_mask': masks, 'generation_config': generation_config, 'pixel_values': torch.cat([row['pixel_values'] for row in rows], dim=0).to(device), 'image_grid_thw': torch.cat([row['image_grid_thw'] for row in rows], dim=0).to(device)}
            responses = model.generate(**kwargs, use_model_defaults=False, do_sample=False, num_beams=1, max_new_tokens=64, repetition_penalty=1.0)[:, width:]
            texts = engine.tokenizer.batch_decode(responses, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            stop_ids = generation_config.eos_token_id
            if isinstance(stop_ids, int):
                stop_ids = [stop_ids]
            lengths = []
            for tokens in responses.tolist():
                length = next((i + 1 for i, value in enumerate(tokens) if value in stop_ids), len(tokens))
                lengths.append(length)
            return list(zip(texts, lengths))

        # Verify batched left-padding and visual concatenation against the existing chat engine.
        status.update(state='checking_batch_protocol', completed=0)
        write(output / 'status.json', status)
        smoke = []
        for name in sorted({task(row['conversations'][0]['content']) for row in truth}):
            for hard in [False, True]:
                smoke.append(next(index for index, row in enumerate(truth) if task(row['conversations'][0]['content']) == name and Path(row['images'][0]).name.startswith('hard_') == hard))
        single = []
        for index in smoke:
            row = truth[index]
            response = chat.chat([{'role': 'user', 'content': row['conversations'][0]['content']}], images=[str(data / path) for path in row['images']], do_sample=False, num_beams=1, max_new_tokens=64)[0]
            single.append(response.response_text)
        batched = []
        requested_batch = manifest['batch_size']
        for start in range(0, len(smoke), requested_batch):
            batched += [text for text, _ in generate(smoke[start:start + requested_batch])]
        parity = [{'index': index + 1, 'single': a, 'batch': b, 'labels_equal': parse(a) == parse(b)} for index, a, b in zip(smoke, single, batched)]
        batch_size = requested_batch if all(row['labels_equal'] for row in parity) else 1
        effective, _ = model.get_base_model()._prepare_generation_config(generation_config, use_model_defaults=False, do_sample=False, num_beams=1, max_new_tokens=64, repetition_penalty=1.0)
        assert effective.do_sample is False and effective.num_beams == 1 and effective.get_generation_mode().value == 'greedy_search'
        metadata.update(batch_size=batch_size, requested_batch_size=requested_batch, batch_protocol_smoke=parity, verified_generation_mode=effective.get_generation_mode().value, effective_generation_config=effective.to_dict(), model_defaults_fallback_disabled=True, cached_inputs='CPU tensors built once with the original LLaMA-Factory template and multimodal processor')
        write(output / 'evaluation_protocol.json', metadata)
        print('Protocol check completed; batch size ' + str(batch_size), flush=True)

        results = {}
        jobs = manifest['jobs']
        for job in jobs:
            folder = output / job
            folder.mkdir(exist_ok=False)
            if job != 'base':
                model.set_adapter(names[job])
                model.eval()
            guard = model.disable_adapter() if job == 'base' else contextlib.nullcontext()
            status.update(state='predicting', model=job, completed=0, model_started_unix=time.time(), updated_unix=time.time())
            write(output / 'status.json', status)
            predictions = []
            set_seed(42)
            with guard, (folder / 'generated_predictions.jsonl').open('x') as stream:
                for start in range(0, len(truth), batch_size):
                    indices = list(range(start, min(start + batch_size, len(truth))))
                    began = time.monotonic()
                    responses = generate(indices)
                    duration = time.monotonic() - began
                    for index, (text, tokens) in zip(indices, responses):
                        row = truth[index]
                        prediction = {'index': index + 1, 'prompt': row['conversations'][0]['content'], 'label': row['conversations'][1]['content'], 'predict': text, 'images': row['images'], 'generated_tokens': tokens, 'batch_inference_seconds': duration, 'batch_size': len(indices)}
                        stream.write(json.dumps(prediction, ensure_ascii=False) + '\n')
                        predictions.append(prediction)
                    stream.flush()
                    status.update(completed=len(predictions), updated_unix=time.time(), model_elapsed_seconds=time.time() - status['model_started_unix'])
                    write(output / 'status.json', status)
                    if len(predictions) % 80 == 0 or len(predictions) == len(truth):
                        print(json.dumps({key: status[key] for key in ['model', 'completed', 'total_per_model', 'model_elapsed_seconds']}, ensure_ascii=False), flush=True)
            metrics, errors = score(truth, predictions)
            results[job] = metrics
            write(folder / 'metrics.json', metrics)
            write(folder / 'errors.json', errors)
            with (folder / 'errors.csv').open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['index', 'task', 'source', 'image', 'expected', 'predicted', 'raw_prediction', 'error_type'])
                writer.writeheader()
                writer.writerows(errors)
            status['models_finished'] += 1
            write(output / 'partial_results.json', results)
            write(output / 'status.json', status)
            print('MODEL_METRICS=' + json.dumps({'model': job, 'overall': metrics['overall'], 'hard': metrics['by_source']['hard']}, ensure_ascii=False), flush=True)
        for data_split, expected_sha in manifest['split_hashes'].items():
            assert sha(data / (data_split + '.json')) == expected_sha
        for row in manifest['checkpoints']:
            assert sha(Path(row['path']) / 'adapter_model.safetensors') == row['adapter_sha256']
        selected = None
        if manifest.get('perform_selection'):
            assert split == 'val'
            report = select(output, manifest, results)
            selected = report['selected_checkpoint']
        status.update(state='completed', selected_checkpoint=selected, finished_unix=time.time())
        write(output / 'status.json', status)
        print('Completed. Selected checkpoint: ' + str(selected), flush=True)
    except BaseException as exc:
        status.update(state='failed', error=str(exc), traceback=traceback.format_exc(), failed_unix=time.time())
        write(output / 'status.json', status)
        raise


if __name__ == '__main__':
    main()
