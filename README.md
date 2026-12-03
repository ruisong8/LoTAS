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
<a href="https://www.cs.cityu.edu.hk/~rynson/">Rynson W.H. Lau</a><sup>3†</sup>
</span>
<br>
<sup>1</sup>The Hong Kong University of Science and Technology,
<sup>2</sup>Shenzhen Loop Area Institute,
<sup>3</sup>City University of Hong Kong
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

## Additional Resources

Coming soon.

## Acknowledgments

Our implementation is built upon [Mask2Former](https://github.com/facebookresearch/Mask2Former) and [Detectron2](https://github.com/facebookresearch/detectron2). Our DAVSOR benchmark is derived from [DAVSOD](https://github.com/DengPingFan/DAVSOD).

We also thank [RVSOD](https://github.com/Pchank/Ranking-Video-Salient-Object-Detection) and [MSG](https://github.com/zyf-815/VSOR) for releasing their code.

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
