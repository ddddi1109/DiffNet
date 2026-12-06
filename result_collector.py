import os
from openpyxl.styles import PatternFill

import numpy as np
from openpyxl import Workbook
from openpyxl import load_workbook
from openpyxl.styles import Alignment
from openpyxl.styles import Border, Side


def merge(ws, first, last):
    ws.merge_cells(f"{first.coordinate}:{last.coordinate}")

    # 设置合并后单元格的对齐方式为居中
    merged_cell = ws.cell(row=first.row, column=first.column)
    merged_cell.border = Border(bottom=Side(style='medium'))
    merged_cell.alignment = Alignment(horizontal='center', vertical='center')

DEFAULT_METRIC_NAMES = ('Acc.', 'Auc', 'Ap')


def add_metrics(ws, row, results, metric_names=DEFAULT_METRIC_NAMES, prefix=''):
    metric_names = tuple(metric_names)
    for metric_index, metric_name in enumerate(metric_names, start=1):
        cell = ws.cell(row=row + metric_index, column=4, value=prefix + metric_name)
        if metric_index == len(metric_names):
            cell.border = Border(bottom=Side(style='medium'))

    for column, domain_results in enumerate(results, start=5):
        if len(domain_results) != len(metric_names):
            raise ValueError(f'Expected {len(metric_names)} metrics, got {len(domain_results)}.')
        for metric_index, metric_value in enumerate(domain_results, start=1):
            cell = ws.cell(row=row + metric_index, column=column, value=float(metric_value))
            if metric_index == len(metric_names):
                cell.border = Border(bottom=Side(style='medium'))


def add_acc_auc_ap(ws, row, acc_auc_aps, prefix=''):
    add_metrics(ws, row, acc_auc_aps, DEFAULT_METRIC_NAMES, prefix)


def cross_domain_results(model_name, domain, train_indexes, val_indexes, test_indexes, res,
                         file_name='result.xlsx', metric_names=None):
    metric_names = DEFAULT_METRIC_NAMES if metric_names is None else tuple(metric_names)
    metric_count = len(metric_names)
    if metric_count == 0:
        raise ValueError('metric_names must contain at least one metric.')

    res = np.asarray(res)
    if res.ndim != 3 or res.shape[-1] != metric_count:
        raise ValueError(
            'res must have shape (runs, test_domains, metrics); '
            f'got {res.shape} for {metric_count} metrics.'
        )
    if not os.path.exists(file_name):
        # 创建一个工作簿对象
        wb = Workbook()
    else:
        wb = load_workbook(file_name)

    # 激活默认的工作表
    ws = wb.active
    # 确定最后一行的索引
    last_row = ws.max_row

    # 添加新行的数据
    c_title1_f = ws.cell(row=last_row + 2, column=1, value=model_name)
    c_title2_f = ws.cell(row=last_row + 2, column=2, value=','.join(map(str, train_indexes)))
    if val_indexes is None:
        val_value = 'None'
    else:
        val_value = ','.join(map(str, val_indexes))
    c_title3_f = ws.cell(row=last_row + 2, column=3, value=val_value)
    cell = ws.cell(row=last_row + 1, column=4, value=domain)
    cell.border = Border(bottom=Side(style='medium'))
    for col, value in enumerate(test_indexes, start=5):
        cell = ws.cell(row=last_row + 1, column=col, value=value)
        cell.border = Border(bottom=Side(style='medium'))

    for col in range(1, len(test_indexes) + 5):
        cell = ws.cell(row=last_row+1, column=col)
        cell.fill = PatternFill(start_color='ADD8E6', end_color='ADD8E6', fill_type="solid")

    line_count = 1
    for t, value in enumerate(res, start=1):
        start_index = (t - 1) * metric_count + 1
        add_metrics(ws, last_row + start_index, value, metric_names)
        line_count += metric_count

    res = np.mean(res, axis=0)
    add_metrics(ws, last_row + line_count, res, metric_names, prefix='Avg.')

    line_count = line_count + metric_count
    c_title1_l = ws.cell(row=last_row + line_count, column=1)
    c_title2_l = ws.cell(row=last_row + line_count, column=2)
    c_title3_l = ws.cell(row=last_row + line_count, column=3)

    merge(ws, c_title1_f, c_title1_l)
    merge(ws, c_title2_f, c_title2_l)
    merge(ws, c_title3_f, c_title3_l)

    wb.save(file_name)


def append_cross_user_cross_env_results(
        file_name,
        model_name,
        split_info,
        heldout_env,
        eval_envs,
        run_metrics,
        selected_test_users_are_one_based=False,
        extra_note='',
):
    """
    以“扁平表”的形式把跨用户+跨环境实验结果追加写入 Excel。

    run_metrics: np.ndarray, shape = [num_runs, num_eval_envs, 3]
        最后一维依次为 [acc, auc, ap]
    """
    run_metrics = np.asarray(run_metrics, dtype=float)
    eval_envs = list(eval_envs)
    if run_metrics.ndim != 3 or run_metrics.shape[1] != len(eval_envs) or run_metrics.shape[2] != 3:
        raise ValueError(
            'run_metrics shape 必须是 [num_runs, num_eval_envs, 3]，'
            f'当前为 {run_metrics.shape}，eval_envs={eval_envs}'
        )

    if not os.path.exists(file_name):
        wb = Workbook()
        ws = wb.active
        ws.title = 'cross_user_cross_env'
        headers = [
            'model_name', 'heldout_train_env', 'eval_env', 'row_type', 'run_id',
            'acc', 'auc', 'ap', 'acc_std', 'auc_std', 'ap_std',
            'test_users', 'train_users', 'heldout_train_envs', 'eval_envs', 'note'
        ]
        ws.append(headers)
    else:
        wb = load_workbook(file_name)
        ws = wb.active
        if ws.max_row == 1 and ws.cell(row=1, column=1).value is None:
            headers = [
                'model_name', 'heldout_train_env', 'eval_env', 'row_type', 'run_id',
                'acc', 'auc', 'ap', 'acc_std', 'auc_std', 'ap_std',
                'test_users', 'train_users', 'heldout_train_envs', 'eval_envs', 'note'
            ]
            ws.append(headers)

    test_users = list(split_info.get('test_users', []))
    train_users = list(split_info.get('train_users', []))
    if not selected_test_users_are_one_based:
        test_users = [u + 1 for u in test_users]
        train_users = [u + 1 for u in train_users]

    test_users_str = ','.join(map(str, test_users))
    train_users_str = ','.join(map(str, train_users))
    heldout_envs_str = ','.join(map(str, split_info.get('heldout_train_envs', [])))
    eval_envs_str = ','.join(map(str, eval_envs))

    for run_idx in range(run_metrics.shape[0]):
        for env_idx, env in enumerate(eval_envs):
            acc, auc, ap = run_metrics[run_idx, env_idx].tolist()
            ws.append([
                model_name, heldout_env, env, 'run', run_idx + 1,
                acc, auc, ap, None, None, None,
                test_users_str, train_users_str, heldout_envs_str, eval_envs_str, extra_note
            ])

    mean_metrics = np.mean(run_metrics, axis=0)
    std_metrics = np.std(run_metrics, axis=0)
    for env_idx, env in enumerate(eval_envs):
        mean_acc, mean_auc, mean_ap = mean_metrics[env_idx].tolist()
        std_acc, std_auc, std_ap = std_metrics[env_idx].tolist()
        ws.append([
            model_name, heldout_env, env, 'summary', 'mean_std',
            mean_acc, mean_auc, mean_ap, std_acc, std_auc, std_ap,
            test_users_str, train_users_str, heldout_envs_str, eval_envs_str, extra_note
        ])

    overall_mean = np.mean(mean_metrics, axis=0)
    overall_std = np.std(run_metrics.reshape(-1, 3), axis=0)
    ws.append([
        model_name, heldout_env, 'overall_env_mean', 'summary', 'overall',
        overall_mean[0], overall_mean[1], overall_mean[2],
        overall_std[0], overall_std[1], overall_std[2],
        test_users_str, train_users_str, heldout_envs_str, eval_envs_str, extra_note
    ])

    wb.save(file_name)


def _apply_center_with_border(cell):
    thin = Side(style='thin')
    cell.alignment = Alignment(horizontal='center', vertical='center')
    cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)


def _style_rect(ws, row_start, row_end, col_start, col_end, fill_color=None):
    for row in range(row_start, row_end + 1):
        for col in range(col_start, col_end + 1):
            cell = ws.cell(row=row, column=col)
            _apply_center_with_border(cell)
            if fill_color is not None:
                cell.fill = PatternFill(start_color=fill_color, end_color=fill_color, fill_type='solid')


def append_cross_user_cross_env_results_block(
        file_name,
        experiment_title,
        split_info,
        heldout_env,
        eval_envs,
        run_metrics,
        user_std_by_env,
        selected_test_users_are_one_based=False,
        extra_note='',
):
    """
    专用于“跨用户 + 跨干扰”实验的块状 Excel 输出。

    表头全部使用英文，布局为：
    Experiment | Heldout Env | Test Users | Metric | Test Env 2 ... | Overall

    其中 STD 行表示测试用户之间的 accuracy 标准差。
    """
    run_metrics = np.asarray(run_metrics, dtype=np.float64)
    user_std_by_env = np.asarray(user_std_by_env, dtype=np.float64)
    eval_envs = list(eval_envs)

    if run_metrics.ndim != 3 or run_metrics.shape[1] != len(eval_envs) or run_metrics.shape[2] != 3:
        raise ValueError(
            f'run_metrics must be [num_runs, num_eval_envs, 3], got {run_metrics.shape}, eval_envs={eval_envs}'
        )
    if user_std_by_env.ndim != 2 or user_std_by_env.shape[0] != run_metrics.shape[0] or user_std_by_env.shape[1] != len(eval_envs):
        raise ValueError(
            f'user_std_by_env must be [num_runs, num_eval_envs], got {user_std_by_env.shape}, eval_envs={eval_envs}'
        )

    if not os.path.exists(file_name):
        wb = Workbook()
        ws = wb.active
        ws.title = 'cross_user_cross_env'
    else:
        wb = load_workbook(file_name)
        ws = wb.active

    test_users = list(split_info.get('test_users', []))
    if not selected_test_users_are_one_based:
        test_users = [u + 1 for u in test_users]
    test_users_str = ','.join(map(str, test_users))

    mean_metrics = run_metrics.mean(axis=0)
    std_row = user_std_by_env.mean(axis=0)

    overall_metrics = mean_metrics.mean(axis=0)
    overall_std = float(std_row.mean())

    start_row = ws.max_row + 1
    if ws.max_row != 1 or ws.cell(row=1, column=1).value is not None:
        start_row += 1

    header_row = start_row
    first_data_row = start_row + 1
    last_data_row = start_row + 3
    first_env_col = 5
    overall_col = first_env_col + len(eval_envs)

    ws.cell(row=header_row, column=1, value='Experiment')
    ws.cell(row=header_row, column=2, value='Heldout Env')
    ws.cell(row=header_row, column=3, value='Test Users')
    ws.cell(row=header_row, column=4, value='Metric')
    for col_offset, env in enumerate(eval_envs):
        ws.cell(row=header_row, column=first_env_col + col_offset, value=f'Test Env {env}')
    ws.cell(row=header_row, column=overall_col, value='Overall')

    ws.merge_cells(start_row=first_data_row, start_column=1, end_row=last_data_row, end_column=1)
    ws.merge_cells(start_row=first_data_row, start_column=2, end_row=last_data_row, end_column=2)
    ws.merge_cells(start_row=first_data_row, start_column=3, end_row=last_data_row, end_column=3)

    ws.cell(row=first_data_row, column=1, value=experiment_title)
    ws.cell(row=first_data_row, column=2, value=heldout_env)
    ws.cell(row=first_data_row, column=3, value=test_users_str)

    metric_names = ['AVG.ACC±STD', 'AUC', 'AP']
    for i, metric_name in enumerate(metric_names):
        ws.cell(row=first_data_row + i, column=4, value=metric_name)

    for env_idx in range(len(eval_envs)):
        col = first_env_col + env_idx
        ws.cell(
            row=first_data_row,
            column=col,
            value=f'{float(mean_metrics[env_idx, 0]):.4f}±{float(std_row[env_idx]):.4f}'
        )
        ws.cell(row=first_data_row + 1, column=col, value=float(mean_metrics[env_idx, 1]))
        ws.cell(row=first_data_row + 2, column=col, value=float(mean_metrics[env_idx, 2]))

    ws.cell(
        row=first_data_row,
        column=overall_col,
        value=f'{float(overall_metrics[0]):.4f}±{float(overall_std):.4f}'
    )
    ws.cell(row=first_data_row + 1, column=overall_col, value=float(overall_metrics[1]))
    ws.cell(row=first_data_row + 2, column=overall_col, value=float(overall_metrics[2]))

    _style_rect(ws, header_row, header_row, 1, overall_col, fill_color='D9EAF7')
    _style_rect(ws, first_data_row, last_data_row, 1, overall_col)

    if extra_note:
        note_row = last_data_row + 1
        ws.cell(row=note_row, column=1, value='Note')
        ws.cell(row=note_row, column=2, value=extra_note)
        ws.merge_cells(start_row=note_row, start_column=2, end_row=note_row, end_column=overall_col)
        _style_rect(ws, note_row, note_row, 1, overall_col)

    wb.save(file_name)


def append_cross_user_cross_env_user_details(
        file_name,
        experiment_title,
        heldout_env,
        test_env,
        run_idx,
        user_records,
        selected_test_users_are_one_based=False,
):
    """
    将逐用户测试结果保存到单独表中。
    user_records: list[dict]
        each dict contains user_id, acc, samples, correct_samples
    """
    if not os.path.exists(file_name):
        wb = Workbook()
        ws = wb.active
        ws.title = 'user_details'
        ws.append([
            'Experiment', 'Heldout Env', 'Test Env', 'Run',
            'User ID', 'User ACC', 'Samples', 'Correct Samples'
        ])
    else:
        wb = load_workbook(file_name)
        ws = wb.active

    for rec in user_records:
        user_id = int(rec['user_id'])
        if not selected_test_users_are_one_based:
            user_id += 1
        ws.append([
            experiment_title,
            heldout_env,
            test_env,
            run_idx + 1,
            user_id,
            float(rec['acc']),
            int(rec['samples']),
            int(rec['correct_samples']),
        ])

    wb.save(file_name)


if __name__ == '__main__':
    res = np.random.random((5, 5, 3))

    cross_domain_results(model_name='xx',
                         domain=1,
                         train_indexes=[0, 1, 2],
                         val_indexes=[0, 1, 2],
                         test_indexes=[0, 1, 2, 3, 4],
                         res=res,
                         file_name='result.xlsx')

