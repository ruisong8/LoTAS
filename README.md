# LoTAS

<h2>Modeling Long-Term Memory and Temporal Attention Shifts for Video Salient Object Ranking with a New Benchmark</h2>

<span class="author-block">
<a href="https://jiaying.link/">Jiaying Lin</a><sup>1,3*</sup>,
</span>
<span class="author-block">
Rui Song<sup>2*</sup>,
</span>
<span class="author-block">
<a href="https://github.com/guanhuankang">Huankang Guan</a><sup>3</sup>,
</span>
<span class="author-block">
<a href="https://huixingruo.github.io/personal-homepage/#projects">Shuanglin Li</a><sup>2</sup>,
</span>
<span class="author-block">
<a href="https://shuquanye.com/">Shuquan Ye</a><sup>2†</sup>,
</span>
<span class="author-block">
<a href="https://www.cs.cityu.edu.hk/~rynson/">Rynson W.H. Lau</a><sup>4†</sup>
</span>
<br>
<sup>1</sup>The Hong Kong University of Science and Technology,
<sup>2</sup>Shenzhen Loop Area Institute,
<sup>3</sup>City University of Hong Kong,
<sup>4</sup>City University of Hong Kong (Dongguan)
<br>
<sub>* Equal contribution. † Corresponding authors.</sub>

<div align="center">
<br>
  <img src="assets/visual.png"/>
  <img src="assets/dataset.png"/>
</div>

## Installation

### Environment

Our code was developed and tested on Linux with Python 3.10.8, PyTorch 2.1.2+cu121, Torchvision 0.16.2+cu121, and Detectron2 0.6 (built from source). The Python package versions are specified in `requirements.txt`.

Create and activate a Python environment:

```bash
conda create -n lotas python=3.10.8 -y
conda activate lotas
```

Install PyTorch and Torchvision:

```bash
python -m pip install torch==2.1.2 torchvision==0.16.2 \
  --index-url https://download.pytorch.org/whl/cu121
```

Install the remaining dependencies and build Detectron2 from source:

```bash
python -m pip install -r requirements.txt

git clone https://github.com/facebookresearch/detectron2.git ../detectron2
git -C ../detectron2 checkout e0ec4e189d438848521aee7926f9900e114229f5
python -m pip install -e ../detectron2
```

### Deformable Attention

Compilation requires a CUDA toolkit with `nvcc` and a compatible host compiler. `CUDA_HOME` should point to the CUDA toolkit installation.

```bash
cd mask2former/modeling/pixel_decoder/ops
sh make.sh
cd ../../../..
```

Verify the installation:

```bash
python -c "import torch, detectron2, cv2; print(torch.__version__, torch.cuda.is_available())"
python -c "import MultiScaleDeformableAttention; from mask2former import add_maskformer2_config"
```

## Dataset Preparation

Download the following datasets and extract them into the repository root.

| Dataset | Download |
| --- | --- |
| DAVSOR (Ours) | [Google Drive](https://drive.google.com/file/d/13B-eJ5ssCK61VFnk1J4pXFjcTxwPaH-X/view?usp=sharing) |
| RVSOD | [Google Drive](https://drive.google.com/file/d/1eH-wHzw4CPmIg88vTXqP4GuAUNhmtpKU/view?usp=sharing) |

## Configurations

Set the following shell variables from the repository root:

```bash
DAVSOR_CFG=configs/davsor/instance-segmentation/maskformer2_swin_small_coco_instance_temporal_memory_ms_last_change_cdf01_pairwise04_aux_bs4_5k.yaml

RVSOD_CFG=configs/rvsod/instance-segmentation/maskformer2_swin_small_coco_instance_temporal_memory_ms_last_change05_cdf01_pairwise04_aux_bs4_clip12_5k.yaml

R50_CFG=configs/davsor/instance-segmentation/maskformer2_R50_instance_temporal_memory_ms_last_change_cdf01_pairwise04_aux_bs4_5k.yaml
```

## Training

LoTAS was trained using four NVIDIA RTX 4090D GPUs.

Download the COCO instance segmentation pretrained [weights](https://drive.google.com/drive/folders/1CI_0E2MFB-Vt5-WghTFgNGoCNHMrky9G?usp=sharing) and place them in `pretrained/`.

To train LoTAS with a Swin-S backbone on DAVSOR, run:

```bash
python train_net.py --config-file "$DAVSOR_CFG" --num-gpus 4 \
  INPUT.TEMPORAL.CLIP_LEN 12 SOLVER.IMS_PER_BATCH 4 \
  OUTPUT_DIR output/davsor_swin_s
```

To train on a different dataset or with a different backbone, modify `--config-file` accordingly.

## Inference

To evaluate a trained model, first generate the predicted saliency ranking maps.

Alternatively, you can download our precomputed predictions from [Google Drive](https://drive.google.com/drive/folders/1xffYa3TES-Qbzl9VmoBgkOr3l8eTjeBO?usp=sharing) and proceed directly to evaluation.

```bash
python tools/export_davsor_instance_rank.py \
  --config-file "$DAVSOR_CFG" \
  --weights checkpoints/davsor_swin_s_4499.pth \
  --davsor-root davsor --split test \
  --output-dir output/davsor_swin_s_test_t04 \
  --score-threshold 0.4 --min-area 16 --temporal
```

Specify the trained checkpoint using `--weights` and update `--config-file`, `--davsor-root`, and `--output-dir` accordingly.

Our trained weights can be downloaded from [here](https://drive.google.com/drive/folders/1CtRqSYm4BAm4kCOr0gMAI2AnMnrtb5hp?usp=sharing).

## Evaluation

To evaluate the generated predictions on DAVSOR, run:

```bash
python eval_davsor_sor.py \
  --pred-root output/davsor_swin_s_test_t04/score_rank_pred \
  --davsor-root davsor --split test
```

Set `--pred-root` to the directory containing the predicted saliency ranking maps and `--davsor-root` to the dataset root.

## Baseline Predictions

We also provide the prediction maps of the competing methods. 
You can evaluate these predictions using our unified evaluation scripts `eval_davsor_sor.py` and `eval_rvsod_sor.py`.

| Method | RVSOD | DAVSOR |
| :--- | :---: | :---: |
| ASRNet | [Download](https://drive.google.com/file/d/1EkZ33DYYh9eqbgaH1wv20Vbbmm2CC4W8/view?usp=sharing) | [Download](https://drive.google.com/file/d/1JHVIvT44nyU86v7qBX1Cb_zzrLsY96O1/view?usp=sharing) |
| IRSR | - | [Download](https://drive.google.com/file/d/1IpKZktW6Dj1ssK7_-eUl-vEH8CDR7aQF/view?usp=sharing) |
| OCOR | [Download](https://drive.google.com/file/d/1pqKvcO-YSW6pfvB9qY5fY1sDg1DoitEU/view?usp=sharing) | [Download](https://drive.google.com/file/d/1BTr8nSfGX8S_cw_XaeA52EkT4LhMc4c6/view?usp=sharing) |
| SeqRank | [Download](https://drive.google.com/file/d/1L4fS5nhPBbqI0tVJZcN9TSiIiqVA78ps/view?usp=sharing) | [Download](https://drive.google.com/file/d/1nWBSZkhzlUYclmVOPoqQxmNiNH__ht8f/view?usp=sharing) |
| DSGNN | [Download](https://drive.google.com/file/d/1PNIC9c8eNWav4bQ_e-ozEsovunkQoU9h/view?usp=sharing) | [Download](https://drive.google.com/file/d/1y6eIevV7xZAX_cjRXU4THAF63BLH5MPv/view?usp=sharing) |
| QAGNet | [Download](https://drive.google.com/file/d/1lIcBgFCzzfHzjrkPWyOryWMZ3fqExaH4/view?usp=sharing) | [Download](https://drive.google.com/file/d/1U5FDvHL4-HFM1Sx1_qmPFmGF_N2phWaK/view?usp=sharing) |
| SVSNet | [Download](https://drive.google.com/file/d/1stTXpxwAoWe2MhUdztT6E17txmV7aYJu/view?usp=sharing) | [Download](https://drive.google.com/file/d/1ronjYHwdi_c3qS5U86vRREaHIvzMOuWd/view?usp=sharing) |
| MSG | [Download](https://drive.google.com/file/d/1yy0VlMHOZdLfd1BRB90xqNfnpXez3SX5/view?usp=sharing) | [Download](https://drive.google.com/file/d/1FXmif-6du4VWA0d3ypVzyy0gepgY2x7P/view?usp=sharing) |

We also provide our reproducible implementation of [MSG](https://github.com/ruisong8/VSOR-repro).

## Acknowledgments

Our implementation is built upon [Mask2Former](https://github.com/facebookresearch/Mask2Former) and [Detectron2](https://github.com/facebookresearch/detectron2). Our DAVSOR benchmark is derived from [DAVSOD](https://github.com/DengPingFan/DAVSOD).

We also thank [RVSOD and SVSNet](https://github.com/Pchank/Ranking-Video-Salient-Object-Detection), [MSG](https://github.com/zyf-815/VSOR), [ASRNet](https://github.com/SirisAvishek/Attention_Shift_Ranks), [IRSR](https://github.com/dragonlee258079/Saliency-Ranking), [OCOR](https://github.com/GrassBro/OCOR), [SeqRank](https://github.com/guanhuankang/SeqRank), [DSGNN](https://github.com/Wu-ZJ/DSGNN), [QAGNet](https://github.com/EricDengbowen/QAGNet) for releasing their code.

## Citation

If you find our work useful in your research, please consider citing our paper.
```bibtex
@misc{lin2026modelinglongtermmemorytemporal,
      title={Modeling Long-Term Memory and Temporal Attention Shifts for Video Salient Object Ranking with a New Benchmark}, 
      author={Jiaying Lin and Rui Song and Huankang Guan and Shuanglin Li and Shuquan Ye and Rynson W. H. Lau},
      year={2026},
      eprint={2203.17257},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2203.17257}, 
}
```
