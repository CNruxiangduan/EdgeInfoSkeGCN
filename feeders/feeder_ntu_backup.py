import numpy as np
import torch.utils.data as data

from . import tools


class Feeder(data.Dataset):
    """
    NTU feeder.

    Returns (data_numpy, joint_numpy, label, index) when return_joint=True:
      - data_numpy: current modality feature (joint/bone/joint_motion/bone_motion)
      - joint_numpy: always the augmented joint coordinates (for geometry distance in model)
    """

    def __init__(
        self,
        data_path,
        label_path=None,
        split='train',
        random_choose=False,
        random_shift=False,
        random_move=False,
        random_rot=False,
        window_size=-1,
        normalization=False,
        debug=False,
        use_mmap=True,
        p_interval=1,
        frame_sample='resize',
        num_clips=1,
        align=False,
        spatial_flip=False,
        drop_joint=False,
        drop_axis=False,
        bone=False,
        vel=False,
        return_joint=True,
    ):
        """
        :param data_path:
        :param label_path:
        :param split: training set or test set
        :param random_rot: rotate skeleton around xyz axis
        :param window_size: output length
        :param normalization: normalize input sequence
        :param debug:
        :param use_mmap:
        :param p_interval:
        :param frame_sample: 'clips' or 'resize'
        :param align:
        :param bone: use bone modality or not
        :param vel: use motion modality or not
        :param return_joint: if True, also return joint coordinates (for geometry-aware attention)
        """

        self.debug = debug
        self.data_path = data_path
        self.label_path = label_path
        self.split = split
        self.random_choose = random_choose
        self.random_shift = random_shift
        self.random_move = random_move
        self.window_size = window_size
        self.num_clips = num_clips
        self.normalization = normalization
        self.use_mmap = use_mmap
        self.p_interval = p_interval

        self.random_rot = random_rot
        self.align = align
        self.frame_sample = frame_sample
        self.spatial_flip = spatial_flip
        self.drop_joint = drop_joint
        self.drop_axis = drop_axis
        self.bone = bone
        self.vel = vel
        self.return_joint = return_joint

        self.load_data()
        if normalization:
            self.get_mean_map()

    def load_data(self):
        # raw stored as (N,T,150)
        npz_data = np.load(self.data_path)
        if self.split == 'train':
            self.data = npz_data['x_train']
            self.label = np.where(npz_data['y_train'] > 0)[1]
            self.sample_name = ['train_' + str(i) for i in range(len(self.data))]
        elif self.split == 'test':
            self.data = npz_data['x_test']
            self.label = np.where(npz_data['y_test'] > 0)[1]
            self.sample_name = ['test_' + str(i) for i in range(len(self.data))]
        else:
            raise NotImplementedError('data split only supports train/test')

        N, T, _ = self.data.shape
        # reshape to (N,3,T,25,2) == (N,C,T,V,M)
        self.data = self.data.reshape((N, T, 2, 25, 3)).transpose(0, 4, 1, 3, 2)

    def get_mean_map(self):
        data_numpy = self.data
        N, C, T, V, M = data_numpy.shape
        self.mean_map = data_numpy.mean(axis=2, keepdims=True).mean(axis=4, keepdims=True).mean(axis=0)
        self.std_map = (
            data_numpy.transpose((0, 2, 4, 1, 3))
            .reshape((N * T * M, C * V))
            .std(axis=0)
            .reshape((C, 1, V, 1))
        )

    def __len__(self):
        return len(self.label)

    def __iter__(self):
        return self

    def __getitem__(self, index):
        data_numpy = np.array(self.data[index])  # (C,T,V,M)
        label = self.label[index]

        valid_frame_num = np.sum(data_numpy.sum(0).sum(-1).sum(-1) != 0)

        # temporal sampling
        if self.frame_sample == 'clips':
            data_numpy = tools.get_clips(data_numpy[:, :valid_frame_num], self.window_size)
        elif self.frame_sample == 'resize':
            data_numpy = tools.valid_crop_resize(data_numpy, valid_frame_num, self.p_interval, self.window_size)
        else:
            raise ValueError('frame_sample only supports clips or resize')

        # spatial alignment / augmentation
        if self.align:
            data_numpy = tools.align(data_numpy)
        if self.random_rot:
            data_numpy = tools.random_rot(data_numpy)

        # keep augmented joint coordinates for geometry bias
        joint_numpy = data_numpy.copy()

        # build modality feature
        if self.bone:
            bone_data_numpy = np.zeros_like(data_numpy)
            from .bone_pairs import ntu_pairs
            for v1, v2 in ntu_pairs:
                bone_data_numpy[:, :, v1 - 1] = data_numpy[:, :, v1 - 1] - data_numpy[:, :, v2 - 1]
            bone_data_numpy[:, :, 20] = data_numpy[:, :, 20]
            data_numpy = bone_data_numpy
        elif not self.vel:
            # remove global translation except trajectory of joint-21 (index 20)
            trajectory = data_numpy[:, :, 20]
            data_numpy = data_numpy - data_numpy[:, :, 20:21]
            data_numpy[:, :, 20] = trajectory

        if self.vel:
            # temporal difference
            data_numpy[:, :-1] = data_numpy[:, 1:] - data_numpy[:, :-1]
            data_numpy[:, -1] = 0

        if self.return_joint:
            return data_numpy, joint_numpy, label, index
        else:
            return data_numpy, label, index

    def top_k(self, score, top_k):
        rank = score.argsort()
        hit_top_k = [l in rank[i, -top_k:] for i, l in enumerate(self.label)]
        return sum(hit_top_k) * 1.0 / len(hit_top_k)