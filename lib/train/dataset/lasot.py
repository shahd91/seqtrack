import os
import os.path
import torch
import numpy as np
import pandas as pd
import csv
import random
import pickle
from collections import OrderedDict
from .base_video_dataset import BaseVideoDataset
from lib.train.data import jpeg4py_loader
from lib.train.admin import env_settings
#shahd

class Lasot(BaseVideoDataset):
    """LaSOT dataset (restricted to 'electricfan' and 'coin').

    Publication:
        LaSOT: A High-quality Benchmark for Large-scale Single Object Tracking
        Heng Fan et al., CVPR 2019
        https://arxiv.org/pdf/1809.07845.pdf
    """

    def __init__(self, root=None, image_loader=jpeg4py_loader, vid_ids=None,
                 split=None, data_fraction=None, use_cache=True, seed=42):
        """
        Args:
            root (str): Path to the LaSOT dataset.
            image_loader (callable): Function to read images (default: jpeg4py_loader).
            vid_ids (list[int]): Video IDs to use, e.g., [1, 3, 5].
            split (str): 'train' for the official training split.
            data_fraction (float): Fraction of dataset to use (e.g., 0.2 for 20%).
            use_cache (bool): Cache sequence list for faster reloading.
            seed (int): Random seed for reproducibility when sampling.
        """
        root = env_settings().lasot_dir if root is None else root
        super().__init__('LaSOT', root, image_loader)

        # Restrict dataset to only these two classes
        # Load allowed classes from text file
        class_list_file = "/kaggle/working/ass5/class_list.txt"
        with open(class_list_file, "r") as f:
            self.class_list = [x.strip() for x in f.readlines()]

        self.class_to_id = {cls_name: cls_id for cls_id, cls_name in enumerate(self.class_list)}

        self.class_to_id = {cls_name: cls_id for cls_id, cls_name in enumerate(self.class_list)}

        random.seed(seed)

        # Try to load cached sequence list
        cache_file = os.path.join(root, 'lasot_cache.pkl')
        if use_cache and os.path.exists(cache_file):
            with open(cache_file, 'rb') as f:
                self.sequence_list = pickle.load(f)
        else:
            self.sequence_list = self._build_sequence_list(vid_ids, split)

            # Filter only the selected classes
            self.sequence_list = [s for s in self.sequence_list if s.split('-')[0] in self.class_list]

            # Ensure the sequences physically exist
            self.sequence_list = [
                seq for seq in self.sequence_list
                if os.path.exists(os.path.join(self.root, seq.split('-')[0], seq))
            ]

            # Optionally cache for faster loading next time
            if use_cache:
                with open(cache_file, 'wb') as f:
                    pickle.dump(self.sequence_list, f)

        # Use only a fraction of data if specified
        if data_fraction is not None:
            sample_count = max(1, int(len(self.sequence_list) * data_fraction))
            self.sequence_list = random.sample(self.sequence_list, sample_count)

        self.seq_per_class = self._build_class_list()

    def _build_sequence_list(self, vid_ids=None, split=None):
        """Build the list of sequence names."""
        if split is not None:
            if vid_ids is not None:
                raise ValueError("Cannot set both 'split' and 'vid_ids'.")
            ltr_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..')
            if split == 'train':
                file_path = os.path.join(ltr_path, 'data_specs', 'lasot_train_split.txt')
            else:
                raise ValueError(f"Unknown split name '{split}'.")
            sequence_list = pd.read_csv(file_path, header=None).squeeze("columns").tolist()
        elif vid_ids is not None:
            sequence_list = [f"{cls}-{v}" for cls in self.class_list for v in vid_ids]
        else:
            raise ValueError("Set either 'split' or 'vid_ids'.")
        return sequence_list

    def _build_class_list(self):
        """Group sequences by class."""
        seq_per_class = {}
        for seq_id, seq_name in enumerate(self.sequence_list):
            class_name = seq_name.split('-')[0]
            seq_per_class.setdefault(class_name, []).append(seq_id)
        return seq_per_class

    def get_name(self):
        return 'lasot'

    def has_class_info(self):
        return True

    def has_occlusion_info(self):
        return True

    def get_num_sequences(self):
        return len(self.sequence_list)

    def get_num_classes(self):
        return len(self.class_list)

    def get_sequences_in_class(self, class_name):
        return self.seq_per_class[class_name]

    def _read_bb_anno(self, seq_path):
        """Read groundtruth bounding boxes."""
        bb_anno_file = os.path.join(seq_path, "groundtruth.txt")
        gt = pd.read_csv(bb_anno_file, delimiter=',', header=None, dtype=np.float32).values
        return torch.tensor(gt)

    def _read_target_visible(self, seq_path):
        """Read occlusion and out-of-view flags."""
        occlusion_file = os.path.join(seq_path, "full_occlusion.txt")
        out_of_view_file = os.path.join(seq_path, "out_of_view.txt")

        with open(occlusion_file, 'r', newline='') as f:
            occlusion = torch.ByteTensor([int(v) for v in list(csv.reader(f))[0]])
        with open(out_of_view_file, 'r') as f:
            out_of_view = torch.ByteTensor([int(v) for v in list(csv.reader(f))[0]])

        target_visible = ~occlusion & ~out_of_view
        return target_visible

    def _get_sequence_path(self, seq_id):
        seq_name = self.sequence_list[seq_id]
        class_name, vid_id = seq_name.split('-')
        return os.path.join(self.root, class_name, f"{class_name}-{vid_id}")

    def get_sequence_info(self, seq_id):
        seq_path = self._get_sequence_path(seq_id)
        bbox = self._read_bb_anno(seq_path)
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible = self._read_target_visible(seq_path) & valid.byte()
        return {'bbox': bbox, 'valid': valid, 'visible': visible}

    def _get_frame_path(self, seq_path, frame_id):
        """Frames start from 1 in LaSOT."""
        return os.path.join(seq_path, 'img', f"{frame_id + 1:08}.jpg")

    def _get_frame(self, seq_path, frame_id):
        return self.image_loader(self._get_frame_path(seq_path, frame_id))

    def _get_class(self, seq_path):
        return seq_path.split('/')[-2]

    def get_class_name(self, seq_id):
        seq_path = self._get_sequence_path(seq_id)
        return self._get_class(seq_path)

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq_path = self._get_sequence_path(seq_id)
        obj_class = self._get_class(seq_path)
        frame_list = [self._get_frame(seq_path, f_id) for f_id in frame_ids]

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {k: [v[f_id, ...].clone() for f_id in frame_ids] for k, v in anno.items()}

        object_meta = OrderedDict({
            'object_class_name': obj_class,
            'motion_class': None,
            'major_class': None,
            'root_class': None,
            'motion_adverb': None
        })

        return frame_list, anno_frames, object_meta

    def get_annos(self, seq_id, frame_ids, anno=None):
        if anno is None:
            anno = self.get_sequence_info(seq_id)
        return {k: [v[f_id, ...].clone() for f_id in frame_ids] for k, v in anno.items()}
