"""Compare a recorded episode and its rewards across two LIBERO Parquet datasets."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


DATA_DIR = Path(__file__).resolve().parents[2] / 'data' / 'hw2'


def episode_index(parquet):
    index = {}
    for row_number, row in enumerate(parquet.read(columns=['source_file', 'demo_key']).to_pylist()):
        key = (row['source_file'], row['demo_key'])
        if key in index:
            raise ValueError(f'The dataset contains duplicate episode keys: {key}')
        index[key] = row_number
    return index


def read_episode(parquet, row_number):
    for group in range(parquet.num_row_groups):
        count = parquet.metadata.row_group(group).num_rows
        if row_number < count:
            columns = ['img', 'action', 'rewards']
            if 'text_goal' in parquet.schema_arrow.names:
                columns.append('text_goal')
            return parquet.read_row_group(group, columns=columns).slice(row_number, 1).to_pylist()[0]
        row_number -= count
    raise IndexError('Episode row is outside the dataset')


def open_dataset(path):
    return pq.ParquetFile(path / 'train.parquet' if path.is_dir() else path)


def render(left, right, key, labels, output, fps, flip_horizontal):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    frames = [np.asarray(ep['img'], dtype=np.uint8) for ep in (left, right)]
    rewards = [np.asarray(ep['rewards'], dtype=float) for ep in (left, right)]
    actions = [np.asarray(ep['action']) for ep in (left, right)]
    count = len(actions[0])
    if not count or any(len(seq) != count for seq in (*frames, *rewards, *actions)):
        raise ValueError('The matched episodes must have a frame, action, and reward for every step.')
    if not np.allclose(actions[0], actions[1], rtol=0, atol=1e-6):
        raise ValueError('The matched episodes have different action sequences.')
    if flip_horizontal:
        frames = [sequence[:, :, ::-1, :] for sequence in frames]

    fig = plt.figure(figsize=(9.6, 7.2), dpi=100)
    try:
        fig.subplots_adjust(top=.79, bottom=.09, left=.10, right=.96, hspace=.40, wspace=.16)
        fig.text(.10, .952, 'LIBERO episode comparison', fontsize=22, weight='bold')
        title = left.get('text_goal') or right.get('text_goal') or Path(key[0]).stem.replace('_', ' ')
        fig.text(.10, .902, title, fontsize=10, wrap=True)
        progress = fig.text(.10, .848, '', fontsize=10)
        grid = fig.add_gridspec(2, 2)
        colors = ('#9c4118', '#006b72')
        views = []
        for column, (label, color, sequence) in enumerate(zip(labels, colors, frames)):
            ax = fig.add_subplot(grid[0, column])
            ax.set_axis_off()
            ax.set_title(label, color=color, weight='bold', fontsize=11)
            views.append(ax.imshow(sequence[0], interpolation='nearest'))

        plot = fig.add_subplot(grid[1, :])
        steps = np.arange(1, count + 1)
        plot.set(xlim=(.5, count + .5), xlabel='Action step', ylabel='Recorded reward')
        plot.grid(axis='y', alpha=.3)
        for values, color, label, style in zip(rewards, colors, labels, ('--', '-')):
            plot.step(steps, values, where='post', color=color, label=label, ls=style, lw=2)
        plot.legend(loc='best', frameon=False)
        cursor = plot.axvline(1, color='#35475a', lw=1, alpha=.65)
        dots = [plot.scatter([1], [values[0]], color=color, zorder=4)
                for values, color in zip(rewards, colors)]

        def update(index):
            for view, sequence, dot, values in zip(views, frames, dots, rewards):
                view.set_data(sequence[index])
                dot.set_offsets([[index + 1, values[index]]])
            cursor.set_xdata([index + 1, index + 1])
            progress.set_text(
                f'{key[1]}  ·  Step {index + 1}/{count}  ·  '
                f'Left reward {rewards[0][index]:.3f}  ·  Right reward {rewards[1][index]:.3f}'
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        writer = FFMpegWriter(fps=fps, codec='libx264',
                              extra_args=['-pix_fmt', 'yuv420p', '-movflags', '+faststart'])
        with writer.saving(fig, str(output.with_suffix('.mp4')), 100):
            for index in range(count):
                update(index)
                writer.grab_frame()
        fig.savefig(output.with_suffix('.png'), dpi=140)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left', type=Path, default=DATA_DIR / 'libero_spatial_sequence',
                        help='Left dataset directory or Parquet file.')
    parser.add_argument('--right', type=Path, default=DATA_DIR / 'libero_spatial_dense',
                        help='Right dataset directory or Parquet file.')
    parser.add_argument('--source-file', help='Exact source_file value from --list.')
    parser.add_argument('--task', help='Filter by a substring of source_file, such as next_to_the_ramekin.')
    parser.add_argument('--demo-key', help='Episode identifier, such as demo_0.')
    parser.add_argument('--list', action='store_true', help='List matched episodes and exit.')
    parser.add_argument('--flip-horizontal', action='store_true',
                        help='Mirror both recorded views horizontally, as in offline Dreamer preprocessing.')
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--output', type=Path, help='Output path stem for the MP4 and PNG.')
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error('--fps must be positive.')

    left, right = open_dataset(args.left), open_dataset(args.right)
    left_index, right_index = episode_index(left), episode_index(right)
    matches = sorted(
        (source, demo) for source, demo in left_index.keys() & right_index.keys()
        if (not args.source_file or source == args.source_file)
        and (not args.task or args.task.lower() in source.lower())
        and (not args.demo_key or demo == args.demo_key)
    )
    if not matches:
        parser.error('No matching episodes. Use --list to browse the shared episode keys.')
    if args.list:
        for source, demo in matches:
            print(f'{source}\t{demo}')
        return
    if len(matches) != 1:
        parser.error(f'Found {len(matches)} episodes. Use --list and narrow by --source-file and --demo-key.')

    key = matches[0]
    output = args.output or DATA_DIR / 'visualizations' / f'{Path(key[0]).stem}-{key[1]}'
    labels = tuple(path.parent.name if path.name == 'train.parquet' else path.stem
                   for path in (args.left, args.right))
    render(read_episode(left, left_index[key]), read_episode(right, right_index[key]),
           key, labels, output, args.fps, args.flip_horizontal)
    print(output.with_suffix('.mp4'))
    print(output.with_suffix('.png'))


if __name__ == '__main__':
    main()
