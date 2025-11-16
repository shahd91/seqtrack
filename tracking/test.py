import os
import sys
import argparse

env_path = os.path.join(os.path.dirname(__file__), '..')
if env_path not in sys.path:
    sys.path.append(env_path)

from lib.test.evaluation import get_dataset
from lib.test.evaluation.running import run_dataset
from lib.test.evaluation.tracker import Tracker

def run_tracker(tracker_name, tracker_param, run_id=None, dataset_name='otb', sequence=None, debug=0, threads=0,
                num_gpus=0, seq_range=None, classes=None):
    """Run tracker on sequence or dataset.
    args:
        tracker_name: Name of tracking method.
        tracker_param: Name of parameter file.
        run_id: The run id.
        dataset_name: Name of dataset.
        sequence: Sequence number or name.
        seq_range: Sequence range (e.g., "17-20").
        classes: Comma-separated class names (e.g., "coin,electricfan").
        debug: Debug level.
        threads: Number of threads.
    """
    if num_gpus == 0 and threads > 0:
        print("WARNING: GPU not available (num_gpus=0). Forcing threads=0 to prevent multiprocessing CUDA initialization failure.")
        threads = 0
    # ----------------------------------------------------

    dataset = get_dataset(dataset_name)
    trackers = [Tracker(tracker_name, tracker_param, dataset_name, run_id)]

    # If classes is provided, filter dataset to only include specified classes
    if classes is not None:
        class_list = [c.strip() for c in classes.split(',')]
        
        if seq_range is not None:
            # Parse range (e.g., "17-20" -> [17, 18, 19, 20])
            range_parts = seq_range.split('-')
            start_seq = int(range_parts[0])
            end_seq = int(range_parts[1])
            
            # Build sequence list
            sequences_to_run = []
            for class_name in class_list:
                for seq_num in range(start_seq, end_seq + 1):
                    sequences_to_run.append(f"{class_name}-{seq_num}")
        else:
            # No range specified, use all sequences for the specified classes
            sequences_to_run = [s.name for s in dataset if s.object_class in class_list]
        
        # Run sequences
        filtered_dataset = [dataset[seq_name] for seq_name in sequences_to_run if seq_name in [s.name for s in dataset]]
        print(f"\n{'='*60}")
        print(f"Running {len(filtered_dataset)} sequences from classes: {', '.join(class_list)}")
        print(f"{'='*60}\n")
        run_dataset(filtered_dataset, trackers, debug, threads, num_gpus=num_gpus)
    
    elif sequence is not None:
        seq_dataset = [dataset[sequence]]
        run_dataset(seq_dataset, trackers, debug, threads, num_gpus=num_gpus)
    else:
        run_dataset(dataset, trackers, debug, threads, num_gpus=num_gpus)


def main():
    parser = argparse.ArgumentParser(description='Run tracker on sequence or dataset.')
    parser.add_argument('tracker_name', type=str, help='Name of tracking method.')
    parser.add_argument('tracker_param', type=str, help='Name of config file.')
    parser.add_argument('--runid', type=int, default=None, help='The run id.')
    parser.add_argument('--dataset_name', type=str, default='lasot', help='Name of dataset (otb, nfs, uav, got10k_test, lasot, trackingnet, lasot_extension_subset, tnl2k).')
    parser.add_argument('--sequence', type=str, default=None, help='Sequence number or name.')
    parser.add_argument('--seq-range', type=str, default=None, help='Sequence range (e.g., "17-20").')
    parser.add_argument('--classes', type=str, default='electricfan,coin', help='Comma-separated class names (e.g., "coin,electricfan").')
    parser.add_argument('--debug', type=int, default=0, help='Debug level.')
    parser.add_argument('--threads', type=int, default=0, help='Number of threads.')
    parser.add_argument('--num_gpus', type=int, default=0)
    parser.add_argument('--epochs', type=str, default=None)

    args = parser.parse_args()

    try:
        seq_name = int(args.sequence) if args.sequence else None
    except:
        seq_name = args.sequence

    epoch_list = None
    if args.epochs:
        epoch_list = [int(e.strip()) for e in args.epochs.split(',') if e.strip()]

    if epoch_list:
        original_epoch = os.environ.get('SEQTRACK_TEST_EPOCH')
        try:
            for epoch in epoch_list:
                os.environ['SEQTRACK_TEST_EPOCH'] = str(epoch)
                run_id = args.runid if args.runid is not None else epoch
                run_tracker(args.tracker_name, args.tracker_param, run_id, args.dataset_name, seq_name,
                            args.debug, args.threads, num_gpus=args.num_gpus, seq_range=args.seq_range,
                            classes=args.classes)
        finally:
            if original_epoch is None:
                os.environ.pop('SEQTRACK_TEST_EPOCH', None)
            else:
                os.environ['SEQTRACK_TEST_EPOCH'] = original_epoch
    else:
        run_tracker(args.tracker_name, args.tracker_param, args.runid, args.dataset_name, seq_name, args.debug,
                    args.threads, num_gpus=args.num_gpus, seq_range=args.seq_range, classes=args.classes)


if __name__ == '__main__':
    main()