import argparse
import os
import random
from datetime import datetime

import numpy as np
import torch
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, PatternFill, Side
from sklearn.metrics import f1_score, recall_score
from torch.nn.utils.rnn import pad_sequence

from data.rai_ges_dataset import RAIGesDataSplitter
from model.DiffNet import (
    ContrastiveDiffGes,
    VALID_DIFF_ABLATIONS,
    VALID_FUSION_MODES,
    VALID_INPUT_ABLATIONS,
)
import train_core as training_core
from train_core import (
    ModelTrainingManager,
    default_data_type,
    get_dataloader,
    get_lr,
    set_random_seed,
)


def contrastive_diff_ges_collate_fn(datas_and_labels):
    """Build a batch with separate domain and physical-environment labels."""
    datas_and_labels = sorted(datas_and_labels, key=lambda x: x[0].size()[0], reverse=True)
    datas = [item[0] for item in datas_and_labels]
    data_lengths = [len(x) for x in datas]
    datas = pad_sequence(datas, batch_first=True, padding_value=0)
    datas_erasing = pad_sequence([item[1] for item in datas_and_labels], batch_first=True, padding_value=0)
    datas_fill = pad_sequence([item[2] for item in datas_and_labels], batch_first=True, padding_value=0)

    has_environment_id = len(datas_and_labels[0]) == 6
    if not all((len(item) == 6) == has_environment_id for item in datas_and_labels):
        raise ValueError('同一 batch 中不能混用新旧对比学习样本接口')
    if has_environment_id:
        domain_ids = torch.tensor([item[-3] for item in datas_and_labels], dtype=torch.long)
        environment_ids = torch.tensor([item[-2] for item in datas_and_labels], dtype=torch.long)
    else:
        domain_ids = torch.tensor([item[-2] for item in datas_and_labels], dtype=torch.long)
        environment_ids = domain_ids.clone()
    labels = torch.stack([item[-1] for item in datas_and_labels])
    return (datas, datas_erasing, datas_fill, torch.tensor(data_lengths),
            domain_ids, environment_ids, labels)


def safe_unpack_run_model(model, pack, device):
    labels = pack[-1].to(device)
    args = [arg.to(device) for arg in pack[:-1]]
    outputs, labels, loss = model(labels, args)
    return outputs, labels, loss


training_core.unpack_run_model = safe_unpack_run_model


def normalize_user_ids(user_ids, user_ids_are_one_based=False):
    if user_ids is None:
        return None
    normalized = sorted({int(u) - 1 if user_ids_are_one_based else int(u) for u in user_ids})
    for user_id in normalized:
        if user_id < 0 or user_id > 29:
            raise ValueError(f'user id out of range: {user_id}; expected internal ids 0-29')
    return normalized


def get_contrastive_diff_ges_model(
    dataset,
    domain=1,
    contrastive_use_domain_adv=True,
    lambda_frame=1.0,
    lambda_dom=0.2,
    lambda_nce=1.0,
    domain_id_list=None,
    input_ablation='range_angle',
    diff_mode='default',
    fusion_mode='concat',
):
    if domain_id_list is None:
        domain_id_list = (0, 1, 2, 3, 4, 5)
    domain_id_list = tuple(sorted(set(int(x) for x in domain_id_list)))
    model = ContrastiveDiffGes(
        in_channels=1,
        num_classes=dataset.get_class_num(),
        lr=0.001,
        num_domains=len(domain_id_list),
        use_domain_adv=contrastive_use_domain_adv,
        lambda_frame=lambda_frame,
        lambda_dom=lambda_dom,
        lambda_nce=lambda_nce,
        domain_id_list=domain_id_list,
        input_ablation=input_ablation,
        diff_mode=diff_mode,
        fusion_mode=fusion_mode,
    )
    model_name = f'DiffNet_linear_AB_{type(dataset).__name__}_{domain}'
    return model, model_name, contrastive_diff_ges_collate_fn


def split_train_one_env_cross_user_interference(
    data_spliter,
    selected_test_users=None,
    num_test_users=7,
    user_ids_are_one_based=False,
    random_seed=1998,
    train_envs=(5, 6, 7, 8),
    base_train_envs=(0, 1, 2, 3, 4),
    eval_envs=(0, 1, 2, 3, 4, 5, 6, 7, 8),
    need_augmentation=True,
):
    group_a_users = set(range(0, 10)) | set(range(25, 30))
    group_b_users = set(range(10, 25))
    configured_users = getattr(data_spliter, 'allowed_users', None)
    if configured_users is not None:
        configured_users = set(int(user) for user in configured_users)
        group_a_users &= configured_users
        group_b_users &= configured_users
    candidate_test_users = sorted(group_b_users)
    fixed_train_users = sorted(group_a_users)
    train_envs = [int(env) for env in train_envs]
    base_train_envs = [int(env) for env in base_train_envs]
    eval_envs = [int(env) for env in eval_envs]

    if selected_test_users is None:
        rng = random.Random(random_seed)
        selected_test_users = sorted(rng.sample(candidate_test_users, num_test_users))
    else:
        selected_test_users = normalize_user_ids(
            selected_test_users,
            user_ids_are_one_based=user_ids_are_one_based,
        )
        invalid_users = sorted(set(selected_test_users) - set(candidate_test_users))
        if invalid_users:
            raise ValueError(
                f'selected_test_users must be from internal users 10-24 '
                f'(natural users 11-25), invalid={invalid_users}'
            )
        if len(selected_test_users) != num_test_users:
            raise ValueError(f'selected_test_users count must be {num_test_users}')

    test_user_set = set(selected_test_users)
    remaining_candidate_train_users = sorted(set(candidate_test_users) - test_user_set)
    train_users = sorted(set(fixed_train_users) | set(remaining_candidate_train_users))
    train_user_set = set(train_users)

    gesture_to_label = {int(g): idx for idx, g in enumerate(data_spliter.gestures)}
    first_layer_train_samples = []
    first_layer_train_labels = []
    first_layer_test_samples = []
    first_layer_test_labels = []

    all_files = sorted(fn for fn in data_spliter.filenames_set if fn.endswith('.npy'))
    configured_envs = getattr(data_spliter, 'allowed_envs', None)
    for filename in all_files:
        info = data_spliter._parse_sample_info(filename)
        gesture = info['gesture']
        user = info['user']
        env = info['env']
        if gesture not in gesture_to_label:
            continue
        if configured_envs is not None and env not in configured_envs:
            continue

        label = gesture_to_label[gesture]
        if user in train_user_set:
            first_layer_train_samples.append(filename)
            first_layer_train_labels.append(label)
        elif user in test_user_set:
            first_layer_test_samples.append(filename)
            first_layer_test_labels.append(label)

    splits = {}
    split_info = {
        'test_users': selected_test_users,
        'train_users': train_users,
        'fixed_train_users': fixed_train_users,
        'remaining_candidate_train_users': remaining_candidate_train_users,
        'base_train_envs': base_train_envs,
        'train_envs': train_envs,
        'eval_envs': eval_envs,
        'first_layer_train_sample_num': len(first_layer_train_samples),
        'first_layer_test_sample_num': len(first_layer_test_samples),
    }

    for train_env in train_envs:
        allowed_train_envs = sorted(set(base_train_envs) | {int(train_env)})
        excluded_interference_envs = sorted(set(train_envs) - {int(train_env)})
        train_files = []
        train_labels = []
        test_by_env_files = {env: [] for env in eval_envs}
        test_by_env_labels = {env: [] for env in eval_envs}

        for filename, label in zip(first_layer_train_samples, first_layer_train_labels):
            info = data_spliter._parse_sample_info(filename)
            if info['env'] not in allowed_train_envs:
                continue
            train_files.append(filename)
            train_labels.append(label)

        for filename, label in zip(first_layer_test_samples, first_layer_test_labels):
            env = data_spliter._parse_sample_info(filename)['env']
            if env not in test_by_env_files:
                continue
            test_by_env_files[env].append(filename)
            test_by_env_labels[env].append(label)

        train_set = data_spliter._build_raiges_dataset(
            train_files,
            train_labels,
            need_augmentation=need_augmentation,
            retain_fg=False,
        )

        test_by_env = {}
        test_counts = {}
        for env in eval_envs:
            test_set = data_spliter._build_raiges_dataset(
                test_by_env_files[env],
                test_by_env_labels[env],
                need_augmentation=False,
                retain_fg=True,
            )
            test_by_env[env] = test_set
            test_counts[env] = len(test_by_env_files[env])

        splits[train_env] = {
            'train': train_set,
            'test_by_env': test_by_env,
            'meta': {
                'train_env': train_env,
                'allowed_train_envs': allowed_train_envs,
                'excluded_interference_envs': excluded_interference_envs,
                'train_users': train_users,
                'test_users': selected_test_users,
                'train_sample_num': len(train_files),
                'test_sample_num_by_env': test_counts,
            },
        }

    return splits, split_info


def split_train_val_from_dataset(data_spliter, dataset, val_ratio=0.2, seed=1998, need_train_augmentation=True):
    file_names = list(dataset.file_names)
    labels = np.asarray(dataset.labels)
    total_num = len(file_names)
    if total_num == 0:
        raise ValueError('training set is empty')

    rng = np.random.RandomState(seed)
    env_to_indices = {}
    for idx, filename in enumerate(file_names):
        env = data_spliter._parse_sample_info(filename)['env']
        env_to_indices.setdefault(env, []).append(idx)

    train_indices = []
    val_indices = []
    for _, env_indices in sorted(env_to_indices.items()):
        env_indices = np.asarray(env_indices, dtype=np.int64)
        rng.shuffle(env_indices)

        val_num = max(1, int(round(len(env_indices) * val_ratio)))
        if len(env_indices) > 1:
            val_num = min(val_num, len(env_indices) - 1)
        else:
            val_num = 1

        val_indices.extend(env_indices[:val_num].tolist())
        train_indices.extend(env_indices[val_num:].tolist())

    if len(train_indices) == 0:
        train_indices = list(val_indices)
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    train_set = data_spliter._build_raiges_dataset(
        [file_names[i] for i in train_indices],
        labels[train_indices].tolist(),
        need_augmentation=need_train_augmentation,
        retain_fg=False,
    )
    val_set = data_spliter._build_raiges_dataset(
        [file_names[i] for i in val_indices],
        labels[val_indices].tolist(),
        need_augmentation=False,
        retain_fg=False,
    )
    return train_set, val_set


def parse_user_from_filename(filename):
    stem = os.path.splitext(os.path.basename(str(filename)))[0]
    parts = stem.split('_')
    if len(parts) < 2:
        raise ValueError(f'unexpected filename format: {filename}')
    return int(parts[1])


def subset_dataset_by_indices(data_spliter, dataset, indices):
    return data_spliter._build_raiges_dataset(
        [dataset.file_names[i] for i in indices],
        [dataset.labels[i] for i in indices],
        need_augmentation=False,
        retain_fg=True,
    )


def compute_accuracy(pred_label, true_label):
    pred = np.asarray(pred_label, dtype=np.int64)
    true = np.asarray(true_label, dtype=np.int64)
    if true.size == 0:
        return 0.0
    return float((pred == true).mean())


def compute_macro_f1_recall(pred_label, true_label):
    if len(true_label) == 0:
        return 0.0, 0.0
    f1 = f1_score(true_label, pred_label, average='macro', zero_division=0)
    recall = recall_score(true_label, pred_label, average='macro', zero_division=0)
    return float(f1), float(recall)


def compute_sample_std(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size <= 1:
        return 0.0
    return float(np.std(values, ddof=1))


def compute_user_metric_std_for_env(model, data_spliter, test_set, batch_size, collate_fn, train_manager):
    if test_set is None or len(test_set) == 0:
        return np.zeros((5,), dtype=np.float64), []

    user_to_indices = {}
    for idx, filename in enumerate(test_set.file_names):
        user_id = parse_user_from_filename(filename)
        user_to_indices.setdefault(user_id, []).append(idx)

    user_metrics = []
    user_records = []
    for user_id, indices in sorted(user_to_indices.items()):
        user_dataset = subset_dataset_by_indices(data_spliter, test_set, indices)
        user_loader = get_dataloader(
            user_dataset,
            False,
            batch_size,
            collate_fn,
            train_manager.seed_worker,
        )
        prev_need_print = train_manager.need_print_result
        train_manager.need_print_result = False
        try:
            user_acc, _, user_auc, user_ap, pred_label, true_label = train_manager.test_or_val(model, user_loader)
        finally:
            train_manager.need_print_result = prev_need_print

        user_acc = compute_accuracy(pred_label, true_label)
        user_f1, user_recall = compute_macro_f1_recall(pred_label, true_label)
        user_metrics.append([user_acc, user_auc, user_ap, user_f1, user_recall])
        user_records.append({
            'user_id': user_id,
            'acc': user_acc,
            'auc': float(user_auc),
            'ap': float(user_ap),
            'f1': user_f1,
            'recall': user_recall,
            'samples': len(true_label),
            'correct_samples': int(np.sum(np.asarray(pred_label) == np.asarray(true_label))),
        })

    if len(user_metrics) == 0:
        return np.zeros((5,), dtype=np.float64), []
    user_metrics = np.asarray(user_metrics, dtype=np.float64)
    metric_stds = np.asarray(
        [compute_sample_std(user_metrics[:, metric_idx]) for metric_idx in range(user_metrics.shape[1])],
        dtype=np.float64,
    )
    return metric_stds, user_records


def evaluate_testsets_by_env(model, data_spliter, test_by_env, eval_envs, batch_size, collate_fn, train_manager):
    metrics = []
    user_metric_std_list = []
    user_detail_by_env = {}
    for env in eval_envs:
        test_set = test_by_env.get(env)
        if test_set is None or len(test_set) == 0:
            metrics.append([0.0, 0.0, 0.0, 0.0, 0.0])
            user_metric_std_list.append([0.0, 0.0, 0.0, 0.0, 0.0])
            user_detail_by_env[env] = []
            continue

        test_loader = get_dataloader(
            test_set,
            False,
            batch_size,
            collate_fn,
            train_manager.seed_worker,
        )
        acc, _, auc, ap, pred_label, true_label = train_manager.test_or_val(model, test_loader)
        f1, recall = compute_macro_f1_recall(pred_label, true_label)
        metrics.append([acc, auc, ap, f1, recall])

        user_metric_std, user_records = compute_user_metric_std_for_env(
            model=model,
            data_spliter=data_spliter,
            test_set=test_set,
            batch_size=batch_size,
            collate_fn=collate_fn,
            train_manager=train_manager,
        )
        user_metric_std_list.append(user_metric_std)
        user_detail_by_env[env] = user_records

    return np.asarray(metrics, dtype=float), np.asarray(user_metric_std_list, dtype=float), user_detail_by_env


def apply_center_with_border(cell):
    thin = Side(style='thin')
    cell.alignment = Alignment(horizontal='center', vertical='center')
    cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)


def style_rect(ws, row_start, row_end, col_start, col_end, fill_color=None):
    for row in range(row_start, row_end + 1):
        for col in range(col_start, col_end + 1):
            cell = ws.cell(row=row, column=col)
            apply_center_with_border(cell)
            if fill_color is not None:
                cell.fill = PatternFill(start_color=fill_color, end_color=fill_color, fill_type='solid')


def append_summary_block(
    file_name,
    experiment_title,
    split_info,
    train_env,
    eval_envs,
    run_metrics,
    user_metric_std_by_env,
    selected_test_users_are_one_based=False,
    extra_note='',
):
    run_metrics = np.asarray(run_metrics, dtype=np.float64)
    user_metric_std_by_env = np.asarray(user_metric_std_by_env, dtype=np.float64)
    eval_envs = list(eval_envs)

    if not os.path.exists(file_name):
        wb = Workbook()
        ws = wb.active
        ws.title = 'train_one_env_crossUser_inter'
    else:
        wb = load_workbook(file_name)
        ws = wb.active

    test_users = list(split_info.get('test_users', []))
    train_users = list(split_info.get('train_users', []))
    if not selected_test_users_are_one_based:
        test_users = [u + 1 for u in test_users]
        train_users = [u + 1 for u in train_users]

    mean_metrics = run_metrics.mean(axis=0)
    user_metric_std_mean = user_metric_std_by_env.mean(axis=0)
    overall_metrics = mean_metrics.mean(axis=0)
    overall_user_metric_std = user_metric_std_mean.mean(axis=0) if len(user_metric_std_mean) > 0 else np.zeros((5,))

    start_row = ws.max_row + 1
    if ws.max_row != 1 or ws.cell(row=1, column=1).value is not None:
        start_row += 1

    metric_names = [
        'AVG.ACC+/-USER_SAMPLE_STD',
        'AUC+/-USER_SAMPLE_STD',
        'AP+/-USER_SAMPLE_STD',
        'F1+/-USER_SAMPLE_STD',
        'Recall+/-USER_SAMPLE_STD',
    ]
    header_row = start_row
    first_data_row = start_row + 1
    last_data_row = first_data_row + len(metric_names) - 1
    first_env_col = 6
    overall_col = first_env_col + len(eval_envs)

    ws.cell(row=header_row, column=1, value='Experiment')
    ws.cell(row=header_row, column=2, value='Train Env')
    ws.cell(row=header_row, column=3, value='Test Users')
    ws.cell(row=header_row, column=4, value='Train Users')
    ws.cell(row=header_row, column=5, value='Metric')
    for offset, env in enumerate(eval_envs):
        ws.cell(row=header_row, column=first_env_col + offset, value=f'Test Env {env}')
    ws.cell(row=header_row, column=overall_col, value='Overall')

    for col in (1, 2, 3, 4):
        ws.merge_cells(start_row=first_data_row, start_column=col, end_row=last_data_row, end_column=col)

    ws.cell(row=first_data_row, column=1, value=experiment_title)
    ws.cell(row=first_data_row, column=2, value=train_env)
    ws.cell(row=first_data_row, column=3, value=','.join(map(str, test_users)))
    ws.cell(row=first_data_row, column=4, value=','.join(map(str, train_users)))

    for idx, metric_name in enumerate(metric_names):
        ws.cell(row=first_data_row + idx, column=5, value=metric_name)

    for env_idx, _ in enumerate(eval_envs):
        col = first_env_col + env_idx
        for metric_idx in range(len(metric_names)):
            ws.cell(
                row=first_data_row + metric_idx,
                column=col,
                value=(
                    f'{float(mean_metrics[env_idx, metric_idx]):.4f}'
                    f'+/-{float(user_metric_std_mean[env_idx, metric_idx]):.4f}'
                ),
            )

    for metric_idx in range(len(metric_names)):
        ws.cell(
            row=first_data_row + metric_idx,
            column=overall_col,
            value=(
                f'{float(overall_metrics[metric_idx]):.4f}'
                f'+/-{float(overall_user_metric_std[metric_idx]):.4f}'
            ),
        )

    style_rect(ws, header_row, header_row, 1, overall_col, fill_color='D9EAF7')
    style_rect(ws, first_data_row, last_data_row, 1, overall_col)

    if extra_note:
        note_row = last_data_row + 1
        ws.cell(row=note_row, column=1, value='Note')
        ws.cell(row=note_row, column=2, value=extra_note)
        ws.merge_cells(start_row=note_row, start_column=2, end_row=note_row, end_column=overall_col)
        style_rect(ws, note_row, note_row, 1, overall_col)

    wb.save(file_name)


def append_user_details(
    file_name,
    experiment_title,
    train_env,
    test_env,
    run_idx,
    user_records,
    selected_test_users_are_one_based=False,
):
    headers = [
        'Experiment', 'Train Env', 'Test Env', 'Run',
        'User ID', 'User ACC', 'User AUC', 'User AP', 'User F1', 'User Recall',
        'Samples', 'Correct Samples',
    ]
    if not os.path.exists(file_name):
        wb = Workbook()
        ws = wb.active
        ws.title = 'user_details'
        ws.append(headers)
    else:
        wb = load_workbook(file_name)
        ws = wb.active
        existing_headers = [ws.cell(row=1, column=col).value for col in range(1, len(headers) + 1)]
        if existing_headers != headers:
            for col, header in enumerate(headers, start=1):
                ws.cell(row=1, column=col, value=header)

    for record in user_records:
        user_id = int(record['user_id'])
        if not selected_test_users_are_one_based:
            user_id += 1
        ws.append([
            experiment_title,
            train_env,
            test_env,
            run_idx + 1,
            user_id,
            float(record['acc']),
            float(record.get('auc', 0.0)),
            float(record.get('ap', 0.0)),
            float(record.get('f1', 0.0)),
            float(record.get('recall', 0.0)),
            int(record['samples']),
            int(record['correct_samples']),
        ])

    wb.save(file_name)


def train_one_env_cross_user_inter_experiment(
    selected_test_users=(11, 12, 13, 14, 15, 16, 17),
    user_ids_are_one_based=True,
    random_seed=1998,
    augmentation=False,
    epoch=120,
    data_type=None,
    model_type=0,
    batch_size=32,
    val_time=1,
    val_ratio=0.2,
    data_spliter=None,
    train_envs=(5, 6, 7, 8),
    base_train_envs=(0, 1, 2, 3, 4),
    eval_envs=(0, 1, 2, 3, 4, 5, 6, 7, 8),
    contrastive_use_domain_adv=True,
    lambda_frame=1.0,
    lambda_dom=0.2,
    lambda_nce=1.0,
    input_ablation='range_angle',
    diff_mode='default',
    fusion_mode='concat',
    experiment_name='DiffNet_D0F1',
    device=None,
    excel_file=None,
    user_detail_excel_file=None,
):
    if data_spliter is None:
        data_spliter = RAIGesDataSplitter(
            allowed_users=range(0, 30),
            allowed_envs=range(0, 9),
        )
    if data_type is None:
        data_type = default_data_type[model_type]

    set_random_seed(random_seed)
    data_spliter.set_data_type(data_type=data_type)
    data_spliter.set_model_type(model_type)
    if model_type == 0 and hasattr(data_spliter, 'set_return_environment_id'):
        data_spliter.set_return_environment_id(True)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if excel_file is None:
        excel_file = os.path.join(base_dir, 'D0F0_UnseenUser.xlsx')
    if user_detail_excel_file is None:
        user_detail_excel_file = os.path.join(base_dir, 'D0F0_UnseenUser_detail.xlsx')

    splits, split_info = split_train_one_env_cross_user_interference(
        data_spliter=data_spliter,
        selected_test_users=selected_test_users,
        num_test_users=7,
        user_ids_are_one_based=user_ids_are_one_based,
        random_seed=random_seed,
        train_envs=train_envs,
        base_train_envs=base_train_envs,
        eval_envs=eval_envs,
        need_augmentation=augmentation,
    )

    experiment_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_title = f'{experiment_name}_{experiment_timestamp}_epoch{epoch}'
    checkpoint_path = os.path.join(base_dir, 'checkpoint_Unseen_User')
    os.makedirs(checkpoint_path, exist_ok=True)
    all_results = {}

    for train_env in train_envs:
        train_env = int(train_env)
        split_pack = splits[int(train_env)]
        full_train_set = split_pack['train']
        test_by_env = split_pack['test_by_env']
        env_run_metrics = np.zeros((val_time, len(eval_envs), 5), dtype=float)
        user_metric_std_all = np.zeros((val_time, len(eval_envs), 5), dtype=float)
        env_user_detail_rows = []

        for run_idx in range(val_time):
            run_seed = random_seed + int(train_env) * 100 + run_idx
            set_random_seed(run_seed)

            train_set, val_set = split_train_val_from_dataset(
                data_spliter=data_spliter,
                dataset=full_train_set,
                val_ratio=val_ratio,
                seed=run_seed,
                need_train_augmentation=augmentation,
            )

            domain_id_list = None
            if model_type == 0 and hasattr(train_set, 'domain_ids') and train_set.domain_ids is not None:
                domain_id_list = sorted(set(int(x) for x in train_set.domain_ids))

            model, model_name, collate_fn = get_contrastive_diff_ges_model(
                dataset=data_spliter,
                domain=1,
                contrastive_use_domain_adv=contrastive_use_domain_adv,
                lambda_frame=lambda_frame,
                lambda_dom=lambda_dom,
                lambda_nce=lambda_nce,
                domain_id_list=domain_id_list,
                input_ablation=input_ablation,
                diff_mode=diff_mode,
                fusion_mode=fusion_mode,
            )
            model_name = (
                f'{experiment_name}_{model_name}_trainOneEnv{train_env}_run{run_idx}'
            )

            train_manager = ModelTrainingManager(
                device=device,
                class_num=data_spliter.get_class_num(),
                need_confusion_matrix=False,
                checkpoint_path=checkpoint_path,
            )
            train_loader = get_dataloader(
                train_set,
                True,
                batch_size,
                collate_fn,
                train_manager.seed_worker,
                drop_last=True,
            )
            val_loader = get_dataloader(
                val_set,
                False,
                batch_size,
                collate_fn,
                train_manager.seed_worker,
            )

            train_manager.train_and_val(
                model,
                train_loader,
                val_loader,
                total_epoch=epoch,
                lr_list=[get_lr(epoch)],
                model_name=model_name,
            )
            model = train_manager.load_model(model, model_name)

            env_run_metrics[run_idx], user_metric_std_all[run_idx], user_detail_by_env = evaluate_testsets_by_env(
                model=model,
                data_spliter=data_spliter,
                test_by_env=test_by_env,
                eval_envs=eval_envs,
                batch_size=batch_size,
                collate_fn=collate_fn,
                train_manager=train_manager,
            )
            for test_env, user_records in user_detail_by_env.items():
                env_user_detail_rows.append((train_env, test_env, run_idx, user_records))

        all_results[train_env] = {
            'run_metrics': env_run_metrics,
            'user_metric_std_all': user_metric_std_all,
            'mean': np.mean(env_run_metrics, axis=0),
            'user_metric_std_mean': np.mean(user_metric_std_all, axis=0),
            'meta': split_pack['meta'],
        }

        append_summary_block(
            file_name=excel_file,
            experiment_title=experiment_title,
            split_info=split_info,
            train_env=train_env,
            eval_envs=eval_envs,
            run_metrics=all_results[train_env]['run_metrics'],
            user_metric_std_by_env=all_results[train_env]['user_metric_std_all'],
            selected_test_users_are_one_based=user_ids_are_one_based,
            extra_note=(
                f'augmentation={augmentation}, epoch={epoch}, batch_size={batch_size}, '
                f'val_time={val_time}, val_ratio={val_ratio}, '
                f'base_train_envs={list(base_train_envs)}, kept_interference_env={train_env}, '
                f'excluded_interference_envs={all_results[train_env]["meta"]["excluded_interference_envs"]}, '
                f'eval_envs={list(eval_envs)}, model=contrastiveDiffGes, '
                f'domain_adv={contrastive_use_domain_adv}, '
                f'lambda_frame={lambda_frame}, lambda_dom={lambda_dom}, '
                f'lambda_nce={lambda_nce}, input_ablation={input_ablation}, '
                f'diff_mode={diff_mode}, fusion_mode={fusion_mode}, user_std_ddof=1'
            ),
        )

        for detail_train_env, test_env, run_idx, user_records in env_user_detail_rows:
            append_user_details(
                file_name=user_detail_excel_file,
                experiment_title=experiment_title,
                train_env=detail_train_env,
                test_env=test_env,
                run_idx=run_idx,
                user_records=user_records,
                selected_test_users_are_one_based=user_ids_are_one_based,
            )

    return all_results, split_info

###20260812修改

def build_argument_parser():
    parser = argparse.ArgumentParser(
        description='Train ContrastiveDiffGes for the one-environment cross-user experiment.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--cuda',
        type=int,
        default=0,
        help='Physical CUDA device ID selected through CUDA_VISIBLE_DEVICES.',
    )
    parser.add_argument(
        '--experiment-name', '--experiment_name', '--exp-name',
        dest='experiment_name',
        default='DiffNet_D0F1',
        help='Experiment name used in result records and checkpoint names.',
    )
    parser.add_argument(
        '--batch-size', '--batch_size', '--batchsize',
        dest='batch_size',
        type=int,
        default=128,
        help='Training, validation, and test batch size.',
    )
    parser.add_argument(
        '--output-file', '--result-file', '--excel-file',
        dest='output_file',
        default=None,
        help=(
            'Excel file used to store summary results. When specified, user details '
            'are written to a sibling file whose name ends with _detail.xlsx.'
        ),
    )
    parser.add_argument('--epoch', type=int, default=60)
    parser.add_argument(
        '--input-ablation', '--input_ablation',
        dest='input_ablation',
        choices=sorted(VALID_INPUT_ABLATIONS),
        default='range_angle',
        help='Input/branch ablation setting.',
    )
    parser.add_argument(
        '--diff-mode', '--diff_mode',
        dest='diff_mode',
        choices=sorted(VALID_DIFF_ABLATIONS),
        default='default',
        help='Frame-difference module ablation setting.',
    )
    parser.add_argument(
        '--fusion-mode', '--fusion_mode',
        dest='fusion_mode',
        choices=(VALID_FUSION_MODES,),
        default='concat',
        help='Feature-fusion module ablation setting.',
    )
    parser.add_argument(
        '--lambda-frame', '--lambda_frame',
        dest='lambda_frame', type=float, default=1.0,
    )
    parser.add_argument(
        '--lambda-dom', '--lambda_dom',
        dest='lambda_dom', type=float, default=1.0,
    )
    parser.add_argument(
        '--lambda-nce', '--lambda_nce',
        dest='lambda_nce', type=float, default=1.0,
    )
    parser.add_argument('--use-domain-adv', dest='use_domain_adv', action='store_true')
    parser.add_argument('--no-domain-adv', dest='use_domain_adv', action='store_false')
    parser.set_defaults(use_domain_adv=True)
    return parser


def parse_args(argv=None):
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.cuda < 0:
        parser.error('--cuda must be greater than or equal to 0')
    if args.batch_size <= 0:
        parser.error('--batch-size must be greater than 0')
    if args.epoch <= 0:
        parser.error('--epoch must be greater than 0')
    if any(value < 0 for value in (args.lambda_frame, args.lambda_dom, args.lambda_nce)):
        parser.error('loss weights must be greater than or equal to 0')
    args.experiment_name = args.experiment_name.strip()
    if not args.experiment_name:
        parser.error('--experiment-name cannot be empty')
    invalid_name_chars = set('<>:"/\\|?*')
    if invalid_name_chars.intersection(args.experiment_name):
        parser.error('--experiment-name cannot contain Windows filename characters <>:"/\\|?*')
    if args.output_file is not None:
        args.output_file = os.path.abspath(os.path.expanduser(args.output_file))
        if os.path.splitext(args.output_file)[1].lower() != '.xlsx':
            parser.error('--output-file must use the .xlsx extension')
    return args


def main(argv=None):
    args = parse_args(argv)

    # The selected physical GPU is exposed as logical cuda:0 in this process.
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    user_detail_output_file = None
    if args.output_file is not None:
        os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
        output_stem, output_extension = os.path.splitext(args.output_file)
        user_detail_output_file = f'{output_stem}_detail{output_extension}'

    print(
        f'[Config] cuda={args.cuda}, device={device}, '
        f'experiment_name={args.experiment_name}, batch_size={args.batch_size}, '
        f'output_file={args.output_file or "auto"}, '
        f'input_ablation={args.input_ablation}, diff_mode={args.diff_mode}, '
        f'fusion_mode={args.fusion_mode}, use_domain_adv={args.use_domain_adv}, '
        f'lambda_frame={args.lambda_frame:g}, lambda_dom={args.lambda_dom:g}, '
        f'lambda_nce={args.lambda_nce:g}'
    )

    group_ab_users = list(range(0, 30))
    allowed_envs = list(range(0, 9))
    data_spliter = RAIGesDataSplitter(
        allowed_users=group_ab_users,
        allowed_envs=allowed_envs,
    )
    train_one_env_cross_user_inter_experiment(
        selected_test_users=[12, 13, 14, 15, 16, 17, 18],
        user_ids_are_one_based=True,
        random_seed=1998,
        augmentation=False,
        epoch=args.epoch,
        model_type=0,
        data_spliter=data_spliter,
        batch_size=args.batch_size,
        val_time=1,
        train_envs=(5, 6, 7, 8),
        base_train_envs=(0, 1, 2, 3, 4),
        eval_envs=(2, 3, 4, 5, 6, 7, 8),
        contrastive_use_domain_adv=args.use_domain_adv,
        lambda_frame=args.lambda_frame,
        lambda_dom=args.lambda_dom,
        lambda_nce=args.lambda_nce,
        input_ablation=args.input_ablation,
        diff_mode=args.diff_mode,
        fusion_mode=args.fusion_mode,
        experiment_name=args.experiment_name,
        device=device,
        excel_file=args.output_file,
        user_detail_excel_file=user_detail_output_file,
    )


if __name__ == '__main__':
    main()
