"""
Generates the Official Milestone 2 Technical Report (HTML + PDF) for CSE480: Machine Vision.
Reads exact metrics directly from results/tables/*.csv and embeds results/figures/*.png.
"""

import csv
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
REPORT_DIR = ROOT / "report"


def read_csv(name: str):
    with open(TABLES_DIR / name, "r", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def fmt_pct(val: str) -> str:
    if val is None or val == "" or val.lower() == "nan":
        return "—"
    return f"{float(val) * 100.0:.2f}%"


def fmt_num(val: str, decimals: int = 2) -> str:
    if val is None or val == "" or val.lower() == "nan":
        return "—"
    return f"{float(val):,.{decimals}f}"


def fmt_int(val: str) -> str:
    if val is None or val == "" or val.lower() == "nan":
        return "—"
    return f"{int(float(val)):,}"


def fig_uri(filename: str) -> str:
    p = (FIGURES_DIR / filename).resolve()
    return p.as_uri()


def build_architecture_svgs() -> str:
    """Clean inline SVG block diagrams for every network used in Milestones 1 & 2."""
    return """
<div class="legend-bar">
  <span class="leg-item"><span class="swatch sw-in"></span>Input / Output Tensor</span>
  <span class="leg-item"><span class="swatch sw-frozen"></span>Pretrained &amp; Frozen</span>
  <span class="leg-item"><span class="swatch sw-ft"></span>Pretrained &amp; Fine-Tuned</span>
  <span class="leg-item"><span class="swatch sw-new"></span>New Trainable Head / Decoder</span>
</div>

<div class="arch-card">
  <h4>4.1 Reference Frozen Backbone (Milestone 1) &amp; Fine-Tuned Vision Transformer: Swin-Tiny</h4>
  <p class="arch-meta"><strong>Weights:</strong> <code>swin_tiny_patch4_window7_224.ms_in1k</code> (ImageNet-1K) | <strong>Input:</strong> 3&times;224&times;224 | <strong>Output:</strong> 768-D (M1) / 37 logits (M2) | <strong>Params:</strong> 27,547,807 total (M1: 0 trainable; M2 Winner Trial 2: 27,318,217 trainable, 229,590 frozen)</p>
  <svg viewBox="0 0 920 115" class="arch-svg" xmlns="http://www.w3.org/2000/svg">
    <defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker></defs>
    <rect x="8" y="24" width="96" height="62" rx="6" class="b-in"/><text x="56" y="49" class="t-b">RGB Input</text><text x="56" y="67" class="t-s">3&times;224&times;224</text>
    <line x1="104" y1="55" x2="124" y2="55" class="arr"/>
    <rect x="126" y="24" width="112" height="62" rx="6" class="b-frz"/><text x="182" y="45" class="t-b">Patch Embed</text><text x="182" y="61" class="t-s">4&times;4, C=96 (56&times;56)</text><text x="182" y="75" class="t-tag">FROZEN</text>
    <line x1="238" y1="55" x2="258" y2="55" class="arr"/>
    <rect x="260" y="24" width="112" height="62" rx="6" class="b-frz"/><text x="316" y="45" class="t-b">Stage 1 (&times;2)</text><text x="316" y="61" class="t-s">W-MSA, 96&times;56&times;56</text><text x="316" y="75" class="t-tag">FROZEN</text>
    <line x1="372" y1="55" x2="392" y2="55" class="arr"/>
    <rect x="394" y="24" width="118" height="62" rx="6" class="b-ft"/><text x="453" y="45" class="t-b">Stage 2 (&times;2)</text><text x="453" y="61" class="t-s">192&times;28&times;28</text><text x="453" y="75" class="t-tag">FINE-TUNED</text>
    <line x1="512" y1="55" x2="532" y2="55" class="arr"/>
    <rect x="534" y="24" width="118" height="62" rx="6" class="b-ft"/><text x="593" y="45" class="t-b">Stage 3 (&times;6)</text><text x="593" y="61" class="t-s">384&times;14&times;14</text><text x="593" y="75" class="t-tag">FINE-TUNED</text>
    <line x1="652" y1="55" x2="672" y2="55" class="arr"/>
    <rect x="674" y="24" width="112" height="62" rx="6" class="b-ft"/><text x="730" y="45" class="t-b">Stage 4 (&times;2)</text><text x="730" y="61" class="t-s">768&times;7&times;7 + Pool</text><text x="730" y="75" class="t-tag">FINE-TUNED</text>
    <line x1="786" y1="55" x2="806" y2="55" class="arr"/>
    <rect x="808" y="24" width="104" height="62" rx="6" class="b-new"/><text x="860" y="45" class="t-b">Linear Head</text><text x="860" y="61" class="t-s">Drop(0.1)+768&rarr;37</text><text x="860" y="75" class="t-tag">NEW</text>
  </svg>
  <p class="arch-note"><em>Note:</em> In Milestone 1, all four stages were 100% frozen (27.52M params) and the 768-D pooled output fed a scratch K-NN classifier. In Milestone 2 Task 1 (Trial 2 winner), Patch Embed + Stage 1 are frozen while Stages 2–4 and the new 37-class linear head are fine-tuned end-to-end.</p>
</div>

<div class="arch-card">
  <h4>4.2 Convolutional Network Classifier: ResNet-50 (Task 1 VAL Winner &amp; Task 1b HP-Tuned)</h4>
  <p class="arch-meta"><strong>Weights:</strong> <code>resnet50.a1_in1k</code> (ImageNet-1K) | <strong>Input:</strong> 3&times;224&times;224 | <strong>Output:</strong> 37 logits | <strong>Params:</strong> 23,583,845 total (Task 1 Winner: 22,138,917 trainable / 1,444,928 frozen; Task 1b Trial 13: 23,583,845 trainable / 0 frozen)</p>
  <svg viewBox="0 0 920 115" class="arch-svg" xmlns="http://www.w3.org/2000/svg">
    <rect x="8" y="24" width="96" height="62" rx="6" class="b-in"/><text x="56" y="49" class="t-b">RGB Input</text><text x="56" y="67" class="t-s">3&times;224&times;224</text>
    <line x1="104" y1="55" x2="124" y2="55" class="arr"/>
    <rect x="126" y="24" width="112" height="62" rx="6" class="b-frz"/><text x="182" y="45" class="t-b">Stem (Conv7&times;7)</text><text x="182" y="61" class="t-s">BN+MaxPool 64&times;56</text><text x="182" y="75" class="t-tag">FRZ(T1)/FT(T1b)</text>
    <line x1="238" y1="55" x2="258" y2="55" class="arr"/>
    <rect x="260" y="24" width="112" height="62" rx="6" class="b-frz"/><text x="316" y="45" class="t-b">Layer 1 (&times;3)</text><text x="316" y="61" class="t-s">Bottleneck 256&times;56</text><text x="316" y="75" class="t-tag">FRZ(T1)/FT(T1b)</text>
    <line x1="372" y1="55" x2="392" y2="55" class="arr"/>
    <rect x="394" y="24" width="118" height="62" rx="6" class="b-frz"/><text x="453" y="45" class="t-b">Layer 2 (&times;4)</text><text x="453" y="61" class="t-s">Bottleneck 512&times;28</text><text x="453" y="75" class="t-tag">FRZ(T1)/FT(T1b)</text>
    <line x1="512" y1="55" x2="532" y2="55" class="arr"/>
    <rect x="534" y="24" width="118" height="62" rx="6" class="b-ft"/><text x="593" y="45" class="t-b">Layer 3 (&times;6)</text><text x="593" y="61" class="t-s">Bottleneck 1024&times;14</text><text x="593" y="75" class="t-tag">FINE-TUNED</text>
    <line x1="652" y1="55" x2="672" y2="55" class="arr"/>
    <rect x="674" y="24" width="112" height="62" rx="6" class="b-ft"/><text x="730" y="45" class="t-b">Layer 4 (&times;3)</text><text x="730" y="61" class="t-s">2048&times;7&times;7 + GAP</text><text x="730" y="75" class="t-tag">FINE-TUNED</text>
    <line x1="786" y1="55" x2="806" y2="55" class="arr"/>
    <rect x="808" y="24" width="104" height="62" rx="6" class="b-new"/><text x="860" y="45" class="t-b">FC Head</text><text x="860" y="61" class="t-s">Drop(0.1)+2048&rarr;37</text><text x="860" y="75" class="t-tag">NEW</text>
  </svg>
</div>

<div class="arch-card">
  <h4>4.3 Architecture of Choice (Modern ConvNet): ConvNeXt-Tiny (Highest TEST Accuracy: 93.16%)</h4>
  <p class="arch-meta"><strong>Weights:</strong> <code>convnext_tiny.fb_in1k</code> (ImageNet-1K) | <strong>Input:</strong> 3&times;224&times;224 | <strong>Output:</strong> 37 logits | <strong>Params:</strong> 27,848,581 total (Winner Trial 1: 27,605,797 trainable, 242,784 frozen)</p>
  <svg viewBox="0 0 920 115" class="arch-svg" xmlns="http://www.w3.org/2000/svg">
    <rect x="8" y="24" width="96" height="62" rx="6" class="b-in"/><text x="56" y="49" class="t-b">RGB Input</text><text x="56" y="67" class="t-s">3&times;224&times;224</text>
    <line x1="104" y1="55" x2="124" y2="55" class="arr"/>
    <rect x="126" y="24" width="112" height="62" rx="6" class="b-frz"/><text x="182" y="45" class="t-b">Patchify Stem</text><text x="182" y="61" class="t-s">4&times;4 Conv, 96&times;56</text><text x="182" y="75" class="t-tag">FROZEN</text>
    <line x1="238" y1="55" x2="258" y2="55" class="arr"/>
    <rect x="260" y="24" width="112" height="62" rx="6" class="b-frz"/><text x="316" y="45" class="t-b">Stage 1 (&times;3)</text><text x="316" y="61" class="t-s">7&times;7 DWConv 96&times;56</text><text x="316" y="75" class="t-tag">FROZEN</text>
    <line x1="372" y1="55" x2="392" y2="55" class="arr"/>
    <rect x="394" y="24" width="118" height="62" rx="6" class="b-ft"/><text x="453" y="45" class="t-b">Stage 2 (&times;3)</text><text x="453" y="61" class="t-s">192&times;28&times;28</text><text x="453" y="75" class="t-tag">FINE-TUNED</text>
    <line x1="512" y1="55" x2="532" y2="55" class="arr"/>
    <rect x="534" y="24" width="118" height="62" rx="6" class="b-ft"/><text x="593" y="45" class="t-b">Stage 3 (&times;9)</text><text x="593" y="61" class="t-s">384&times;14&times;14</text><text x="593" y="75" class="t-tag">FINE-TUNED</text>
    <line x1="652" y1="55" x2="672" y2="55" class="arr"/>
    <rect x="674" y="24" width="112" height="62" rx="6" class="b-ft"/><text x="730" y="45" class="t-b">Stage 4 (&times;3)</text><text x="730" y="61" class="t-s">768&times;7&times;7 + LN</text><text x="730" y="75" class="t-tag">FINE-TUNED</text>
    <line x1="786" y1="55" x2="806" y2="55" class="arr"/>
    <rect x="808" y="24" width="104" height="62" rx="6" class="b-new"/><text x="860" y="45" class="t-b">Linear Head</text><text x="860" y="61" class="t-s">Drop(0.1)+768&rarr;37</text><text x="860" y="75" class="t-tag">NEW</text>
  </svg>
</div>

<div class="arch-card">
  <h4>4.4 Semantic Segmentation Network: U-Net with Pretrained ResNet-34 Encoder</h4>
  <p class="arch-meta"><strong>Library:</strong> <code>segmentation_models_pytorch.Unet</code> (ImageNet ResNet-34 encoder) | <strong>Input:</strong> 3&times;256&times;256 | <strong>Output:</strong> 3&times;256&times;256 pixel logits ({pet, background, border}) | <strong>Params:</strong> 24,436,659 total (100% trainable: 21.28M pretrained encoder + 3.15M new decoder &amp; segmentation head)</p>
  <svg viewBox="0 0 920 155" class="arch-svg" xmlns="http://www.w3.org/2000/svg">
    <rect x="8" y="46" width="90" height="58" rx="6" class="b-in"/><text x="53" y="70" class="t-b">RGB Input</text><text x="53" y="88" class="t-s">3&times;256&times;256</text>
    <line x1="98" y1="75" x2="118" y2="75" class="arr"/>
    <rect x="120" y="34" width="128" height="82" rx="6" class="b-ft"/><text x="184" y="56" class="t-b">ResNet-34 Enc</text><text x="184" y="72" class="t-s">Stages 1–2</text><text x="184" y="87" class="t-s">64&times;128 &rarr; 128&times;32</text><text x="184" y="103" class="t-tag">FINE-TUNED</text>
    <line x1="248" y1="75" x2="268" y2="75" class="arr"/>
    <rect x="270" y="34" width="128" height="82" rx="6" class="b-ft"/><text x="334" y="56" class="t-b">ResNet-34 Enc</text><text x="334" y="72" class="t-s">Stages 3–4 (Bottle)</text><text x="334" y="87" class="t-s">256&times;16 &rarr; 512&times;8</text><text x="334" y="103" class="t-tag">FINE-TUNED</text>
    <line x1="398" y1="75" x2="418" y2="75" class="arr"/>
    <rect x="420" y="34" width="138" height="82" rx="6" class="b-new"/><text x="489" y="56" class="t-b">U-Net Decoder</text><text x="489" y="72" class="t-s">5&times; UpConv + Concat</text><text x="489" y="87" class="t-s">256&rarr;128&rarr;64&rarr;32&rarr;16</text><text x="489" y="103" class="t-tag">NEW</text>
    <line x1="558" y1="75" x2="578" y2="75" class="arr"/>
    <rect x="580" y="42" width="132" height="66" rx="6" class="b-new"/><text x="646" y="64" class="t-b">Seg Head (3&times;3)</text><text x="646" y="80" class="t-s">Conv 16&rarr;3 classes</text><text x="646" y="95" class="t-tag">NEW</text>
    <line x1="712" y1="75" x2="732" y2="75" class="arr"/>
    <rect x="734" y="46" width="176" height="58" rx="6" class="b-in"/><text x="822" y="70" class="t-b">Trimap Logits</text><text x="822" y="88" class="t-s">3&times;256&times;256 (argmax)</text>
    <!-- Skip connection arc -->
    <path d="M 184 34 C 184 6, 489 6, 489 34" fill="none" stroke="#0f766e" stroke-width="2" stroke-dasharray="5,3" marker-end="url(#arr)"/>
    <text x="336" y="18" class="t-skip">Multi-Scale Skip Connections (128, 64, 32, 16)</text>
  </svg>
</div>

<div class="arch-card">
  <h4>4.5 Instance Segmentation Network: Mask R-CNN (ResNet-50 FPN v2)</h4>
  <p class="arch-meta"><strong>Weights:</strong> <code>MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT</code> (COCO) | <strong>Input:</strong> 3&times;256&times;256 | <strong>Output:</strong> Boxes [N,4], Labels {1=pet}, Scores [N], Masks [N,1,256,256] | <strong>Params:</strong> 45,880,411 total (45,655,067 trainable; 225,344 frozen in ResNet stem + Layer 1)</p>
  <svg viewBox="0 0 920 148" class="arch-svg" xmlns="http://www.w3.org/2000/svg">
    <rect x="8" y="44" width="84" height="58" rx="6" class="b-in"/><text x="50" y="68" class="t-b">RGB</text><text x="50" y="85" class="t-s">3&times;256&times;256</text>
    <line x1="92" y1="73" x2="110" y2="73" class="arr"/>
    <rect x="112" y="34" width="128" height="78" rx="6" class="b-frz"/><text x="176" y="56" class="t-b">ResNet-50 Stem</text><text x="176" y="72" class="t-s">+ Layer 1 (225K)</text><text x="176" y="92" class="t-tag">FROZEN</text>
    <line x1="240" y1="73" x2="258" y2="73" class="arr"/>
    <rect x="260" y="34" width="144" height="78" rx="6" class="b-ft"/><text x="332" y="56" class="t-b">Layers 2–4 + FPN</text><text x="332" y="72" class="t-s">Multi-scale P2–P6</text><text x="332" y="92" class="t-tag">FINE-TUNED</text>
    <line x1="404" y1="73" x2="422" y2="73" class="arr"/>
    <rect x="424" y="34" width="136" height="78" rx="6" class="b-ft"/><text x="492" y="56" class="t-b">RPN + RoIAlign</text><text x="492" y="72" class="t-s">7&times;7 Box / 14&times;14 Mask</text><text x="492" y="92" class="t-tag">FINE-TUNED</text>
    <line x1="560" y1="56" x2="594" y2="34" class="arr"/>
    <line x1="560" y1="90" x2="594" y2="112" class="arr"/>
    <rect x="596" y="8" width="178" height="54" rx="6" class="b-new"/><text x="685" y="29" class="t-b">FastRCNNPredictor</text><text x="685" y="45" class="t-s">2 classes (bg, pet) + 4 box coords</text>
    <rect x="596" y="84" width="178" height="54" rx="6" class="b-new"/><text x="685" y="105" class="t-b">MaskRCNNPredictor</text><text x="685" y="121" class="t-s">ConvT+Conv 256&rarr;2 (28&times;28&rarr;256&times;256)</text>
    <line x1="774" y1="35" x2="798" y2="55" class="arr"/>
    <line x1="774" y1="111" x2="798" y2="91" class="arr"/>
    <rect x="800" y="40" width="112" height="66" rx="6" class="b-in"/><text x="856" y="65" class="t-b">Detections</text><text x="856" y="82" class="t-s">Box + Pet Mask</text>
  </svg>
</div>
"""


def build_html() -> str:
    t21 = read_csv("table_2_1_classifiers.csv")
    t22 = read_csv("table_2_2_semantic_seg.csv")
    t23 = read_csv("table_2_3_instance_seg.csv")
    t24 = read_csv("table_2_4_hp_tuning.csv")
    trials_cls = read_csv("m2_classifier_trials.csv")
    pet_cmp = read_csv("m2_pet_iou_comparison.csv")

    # Build Table 2.1 rows
    t21_rows = ""
    for r in t21:
        cls = ' class="winner-row"' if r["arch_key"] == "convnext_tiny" else (' class="val-winner-row"' if r["arch_key"] == "resnet50" else "")
        t21_rows += f"""
        <tr{cls}>
          <td><strong>{r['model']}</strong></td>
          <td>{r['family']}</td>
          <td><code>{r['best_trial_setting']}</code></td>
          <td>{fmt_pct(r['val_accuracy'])}</td>
          <td>{fmt_pct(r['test_accuracy'])}</td>
          <td>{fmt_pct(r['test_macro_f1'])}</td>
          <td>{fmt_int(r['total_params'])}</td>
          <td>{fmt_int(r['trainable_params'])}</td>
          <td>{fmt_num(r['model_size_mb'], 2)}</td>
          <td>{fmt_num(r['train_time_sec'], 1)}</td>
          <td>{fmt_num(r['inference_ms_per_image'], 2)}</td>
        </tr>"""

    # Build Table 2.2 rows
    t22_rows = ""
    for r in t22:
        is_c = r["is_chosen"].strip().lower() == "true"
        cls = ' class="winner-row"' if is_c else ""
        tag = "<strong>Yes</strong>" if is_c else "No"
        t22_rows += f"""
        <tr{cls}>
          <td>{r['setting_id']}</td>
          <td>{r['lr']}</td>
          <td>{r['epochs']}</td>
          <td>{fmt_pct(r['val_mean_iou'])}</td>
          <td>{fmt_pct(r['val_iou_pet'])}</td>
          <td>{fmt_pct(r['val_iou_background'])}</td>
          <td>{fmt_pct(r['val_iou_border'])}</td>
          <td>{fmt_pct(r['val_pixel_acc'])}</td>
          <td>{fmt_num(r['train_time_sec'], 1)}</td>
          <td>{tag}</td>
          <td>{fmt_pct(r['test_mean_iou'])}</td>
          <td>{fmt_pct(r['test_iou_pet'])}</td>
          <td>{fmt_pct(r['test_iou_background'])}</td>
          <td>{fmt_pct(r['test_iou_border'])}</td>
          <td>{fmt_pct(r['test_pixel_acc'])}</td>
          <td>{fmt_num(r['test_inference_ms_per_image'], 2)}</td>
        </tr>"""

    # Build Table 2.3 rows
    t23_rows = ""
    for r in t23:
        is_c = r["is_chosen"].strip().lower() == "true"
        cls = ' class="winner-row"' if is_c else ""
        tag = "<strong>Yes</strong>" if is_c else "No"
        t23_rows += f"""
        <tr{cls}>
          <td>{r['setting_id']}</td>
          <td>{r['lr']}</td>
          <td>{r['epochs']}</td>
          <td>{fmt_pct(r['val_box_ap_50'])}</td>
          <td>{fmt_pct(r['val_box_ap_50_95'])}</td>
          <td>{fmt_pct(r['val_mask_ap_50'])}</td>
          <td>{fmt_pct(r['val_mask_ap_50_95'])}</td>
          <td>{fmt_num(r['train_time_sec'], 1)}</td>
          <td>{tag}</td>
          <td>{fmt_pct(r['test_box_ap_50'])}</td>
          <td>{fmt_pct(r['test_box_ap_50_95'])}</td>
          <td>{fmt_pct(r['test_mask_ap_50'])}</td>
          <td>{fmt_pct(r['test_mask_ap_50_95'])}</td>
          <td>{fmt_pct(r['test_pet_iou'])}</td>
          <td>{fmt_num(r['test_inference_ms_per_image'], 2)}</td>
        </tr>"""

    # Build Table 2.4 rows (all 20 trials)
    t24_rows = ""
    for r in t24:
        is_c = r["is_chosen"].strip().lower() == "true"
        cls = ' class="winner-row"' if is_c else ""
        tag = "<strong>CHOSEN</strong>" if is_c else ""
        t24_rows += f"""
        <tr{cls}>
          <td>{r['trial_id']}</td>
          <td>{float(r['learning_rate']):.2e}</td>
          <td>{float(r['weight_decay']):.2e}</td>
          <td>{r['batch_size']}</td>
          <td>{r['dropout']}</td>
          <td>{r['label_smoothing']}</td>
          <td>{r['aug_strength']}</td>
          <td>{r['num_frozen_stages']}</td>
          <td>{r['best_epoch']}/{r['epochs_run']}</td>
          <td>{fmt_pct(r['val_accuracy'])}</td>
          <td>{fmt_num(r['train_time_sec'], 1)}</td>
          <td>{tag}</td>
          <td>{fmt_pct(r['test_accuracy_once'])}</td>
          <td>{fmt_pct(r['test_macro_f1_once'])}</td>
        </tr>"""

    # Build Pet IoU comparison rows
    pet_rows = ""
    for r in pet_cmp:
        pet_rows += f"""
        <tr>
          <td><strong>{r['model']}</strong></td>
          <td>{fmt_int(r['test_images'])}</td>
          <td>{fmt_pct(r['pet_iou_global'])}</td>
          <td>{fmt_pct(r['pet_iou_mean_per_image'])}</td>
          <td>&plusmn;{fmt_pct(r['pet_iou_std_per_image'])}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>CSE480: Machine Vision — Milestone 2 Report</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 15mm 18mm 15mm;
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 9pt;
      color: #64748b;
    }}
    @bottom-left {{
      content: "CSE480: Machine Vision — Milestone 2 Report (Fall 2026)";
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 9pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    @bottom-right {{ content: none; }}
    @bottom-left {{ content: none; }}
  }}
  body {{
    font-family: 'Segoe UI', Calibri, Arial, sans-serif;
    font-size: 10pt;
    line-height: 1.48;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  /* Cover Page */
  .cover-page {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 255mm;
    padding: 10mm 6mm;
    box-sizing: border-box;
  }}
  .cover-header {{
    border-bottom: 3px solid #1e3a8a;
    padding-bottom: 12px;
  }}
  .cover-header h3 {{ margin: 0; font-size: 13pt; color: #0f172a; letter-spacing: 0.4px; }}
  .cover-header p {{ margin: 3px 0 0; font-size: 10.5pt; color: #334155; }}
  .cover-center {{
    text-align: center;
    margin: 28mm 0;
  }}
  .cover-course {{ font-size: 17pt; font-style: italic; color: #1e3a8a; margin-bottom: 10px; }}
  .cover-title {{ font-size: 26pt; font-weight: 800; color: #0f172a; margin: 0 0 8px; }}
  .cover-subtitle {{ font-size: 13pt; color: #475569; margin: 0 0 28px; }}
  .cover-box {{
    display: inline-block;
    text-align: left;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 16px 28px;
    background: #f8fafc;
    margin: 8px auto;
    min-width: 340px;
  }}
  .cover-box h4 {{
    text-align: center;
    margin: 0 0 10px;
    font-size: 11pt;
    text-decoration: underline;
    color: #0f172a;
  }}
  .team-table {{ width: 100%; border-collapse: collapse; font-size: 10.5pt; }}
  .team-table td {{ padding: 4px 10px; border: none; }}
  .team-table td:last-child {{ text-align: right; font-family: Consolas, monospace; color: #1e3a8a; font-weight: 600; }}
  .cover-footer {{ text-align: center; font-size: 11pt; color: #334155; border-top: 1px solid #cbd5e1; padding-top: 10px; }}

  /* Headings */
  h1 {{
    font-size: 16pt;
    color: #1e3a8a;
    border-bottom: 2px solid #1e3a8a;
    padding-bottom: 4px;
    margin-top: 18px;
    margin-bottom: 10px;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 12.5pt;
    color: #0f172a;
    margin-top: 14px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }}
  h4 {{
    font-size: 10.5pt;
    color: #1e3a8a;
    margin: 6px 0 4px;
  }}
  .page-break {{ page-break-before: always; }}
  p {{ margin: 6px 0; text-align: justify; }}
  ul {{ margin: 6px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 3px; }}

  /* Summary KPI Grid */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 12px 0 14px;
  }}
  .kpi-card {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #1e3a8a;
    border-radius: 6px;
    padding: 9px 10px;
    text-align: center;
  }}
  .kpi-val {{ font-size: 15pt; font-weight: 800; color: #1e3a8a; }}
  .kpi-lbl {{ font-size: 8.5pt; color: #475569; margin-top: 2px; }}

  /* Callout */
  .callout {{
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 9px 12px;
    border-radius: 4px;
    margin: 10px 0;
    font-size: 9.6pt;
  }}

  /* Tables */
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px;
    font-size: 8.1pt;
    page-break-inside: avoid;
  }}
  table.data-table.compact {{ font-size: 7.4pt; }}
  table.data-table th {{
    background: #1e3a8a;
    color: #ffffff;
    padding: 5px 4px;
    text-align: center;
    font-weight: 600;
    border: 1px solid #1e3a8a;
  }}
  table.data-table td {{
    padding: 4px 4px;
    text-align: center;
    border: 1px solid #cbd5e1;
  }}
  table.data-table td:first-child {{ text-align: left; padding-left: 6px; }}
  table.data-table tbody tr:nth-child(even) {{ background: #f8fafc; }}
  table.data-table tr.winner-row {{ background: #dcfce7 !important; font-weight: 600; }}
  table.data-table tr.val-winner-row {{ background: #fef9c3 !important; }}
  .table-caption {{
    font-size: 9.2pt;
    font-weight: 700;
    color: #0f172a;
    margin-top: 10px;
    margin-bottom: 3px;
    page-break-after: avoid;
  }}

  /* Figures */
  .fig-block {{
    margin: 10px 0 14px;
    page-break-inside: avoid;
    text-align: center;
  }}
  .fig-block img {{
    max-width: 100%;
    max-height: 118mm;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    object-fit: contain;
  }}
  .fig-grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}
  .fig-grid-2 img {{
    width: 100%;
    max-height: 78mm;
    object-fit: contain;
    border: 1px solid #e2e8f0;
  }}
  .fig-caption {{
    font-size: 8.8pt;
    font-weight: 700;
    color: #334155;
    margin-top: 4px;
  }}
  .interp {{
    text-align: justify;
    font-size: 9.4pt;
    margin: 5px 0 10px;
    padding: 6px 10px;
    background: #f8fafc;
    border-left: 3px solid #64748b;
  }}

  /* Architecture Diagrams */
  .legend-bar {{
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
    font-size: 8.5pt;
    margin: 6px 0 10px;
    padding: 6px 10px;
    background: #f1f5f9;
    border-radius: 5px;
  }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .swatch {{ width: 13px; height: 13px; border-radius: 3px; display: inline-block; border: 1px solid #475569; }}
  .sw-in {{ background: #e2e8f0; }}
  .sw-frozen {{ background: #dbeafe; }}
  .sw-ft {{ background: #fef3c7; }}
  .sw-new {{ background: #dcfce7; }}
  .arch-card {{
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px 10px;
    margin-bottom: 10px;
    page-break-inside: avoid;
    background: #ffffff;
  }}
  .arch-meta {{ font-size: 8.3pt; color: #334155; margin: 2px 0 6px; text-align: left; }}
  .arch-note {{ font-size: 8.2pt; color: #475569; margin: 4px 0 0; }}
  .arch-svg {{ width: 100%; height: auto; display: block; }}
  .b-in {{ fill: #e2e8f0; stroke: #475569; stroke-width: 1.3; }}
  .b-frz {{ fill: #dbeafe; stroke: #1d4ed8; stroke-width: 1.3; }}
  .b-ft {{ fill: #fef3c7; stroke: #b45309; stroke-width: 1.3; }}
  .b-new {{ fill: #dcfce7; stroke: #15803d; stroke-width: 1.3; }}
  .arr {{ stroke: #475569; stroke-width: 1.5; marker-end: url(#arr); }}
  .t-b {{ font-family: 'Segoe UI', Arial; font-size: 11px; font-weight: 700; fill: #0f172a; text-anchor: middle; }}
  .t-s {{ font-family: 'Segoe UI', Arial; font-size: 9.2px; fill: #334155; text-anchor: middle; }}
  .t-tag {{ font-family: 'Segoe UI', Arial; font-size: 8.2px; font-weight: 700; fill: #1e3a8a; text-anchor: middle; }}
  .t-skip {{ font-family: 'Segoe UI', Arial; font-size: 9.5px; font-weight: 700; fill: #0f766e; text-anchor: middle; }}
  code {{ font-family: Consolas, monospace; font-size: 8.6pt; background: #f1f5f9; padding: 1px 3px; border-radius: 3px; }}
</style>
</head>
<body>

<!-- ==================== COVER PAGE ==================== -->
<div class="cover-page">
  <div class="cover-header">
    <h3>AIN SHAMS UNIVERSITY — FACULTY OF ENGINEERING</h3>
    <p>International Credit Hours Engineering Programs (ICHEP) &bull; Mechatronics &amp; Automation Program &bull; Fall 2026</p>
  </div>

  <div class="cover-center">
    <div class="cover-course">CSE480: Machine Vision</div>
    <div class="cover-title">Milestone 2 Technical Report</div>
    <div class="cover-subtitle">Advanced Deep Classification, Hyper-Parameter Optimization, Semantic Segmentation &amp; Instance Segmentation on Oxford-IIIT Pet</div>

    <div class="cover-box">
      <h4>Submitted by</h4>
      <table class="team-table">
        <tr><td>Ramy Ahmed Alloush</td><td>22P0086</td></tr>
        <tr><td>Mohamed Hamdy</td><td>21P0120</td></tr>
        <tr><td>Mohamed Almonady</td><td>22P0203</td></tr>
        <tr><td>Seif Mostafa</td><td>22P0261</td></tr>
        <tr><td>Marwan Ali</td><td>22P0115</td></tr>
      </table>
    </div>
    <br/>
    <div class="cover-box" style="margin-top:12px;">
      <h4>Submitted to</h4>
      <table class="team-table">
        <tr><td style="text-align:center;" colspan="2"><strong>Prof. Hossam Hassan</strong></td></tr>
        <tr><td style="text-align:center;" colspan="2"><strong>Eng. Mohamed Mohana</strong></td></tr>
      </table>
    </div>
  </div>

  <div class="cover-footer">December, 2026 &bull; Repository Tag: <code>m2-final</code></div>
</div>

<!-- ==================== 1. EXECUTIVE SUMMARY (ONE PAGE) ==================== -->
<h1>1. Executive Summary</h1>
<p>
  In Milestone 2, we extend our leakage-free Oxford-IIIT Pet benchmark from Milestone 1 (37 cat and dog breeds, 7,349 images) to end-to-end deep learning pipelines written from scratch in PyTorch: (1) fair fine-tuning of three ImageNet-pretrained classifier families (<strong>ResNet-50</strong>, <strong>Swin-Tiny</strong>, and <strong>ConvNeXt-Tiny</strong>), (2) a 20-trial random hyper-parameter search over 7 hyper-parameters on the validation winner, (3) 3-class pixel-wise semantic segmentation using a pretrained <strong>U-Net (ResNet-34)</strong>, and (4) single-class pet instance segmentation using COCO-pretrained <strong>Mask R-CNN (ResNet-50 FPN v2)</strong>. All experiments reuse the exact locked Milestone 1 index file (<code>features/splits.json</code>) and global seed (<code>42</code>), with every model selected strictly on <strong>VAL (736 images)</strong> and evaluated once on <strong>TEST (3,669 images)</strong>.
</p>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-val">93.16%</div>
    <div class="kpi-lbl">Best Classifier TEST Acc<br/>(ConvNeXt-Tiny, F1 93.00%)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">96.06% / 92.10%</div>
    <div class="kpi-lbl">HP-Tuned ResNet-50<br/>(VAL / TEST Acc, Trial 13)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">81.20% mIoU</div>
    <div class="kpi-lbl">U-Net Semantic Seg TEST<br/>(Pet IoU 88.78%, PixAcc 93.58%)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">98.71% / 77.72%</div>
    <div class="kpi-lbl">Mask R-CNN TEST Mask AP<br/>(@0.5 / @0.5:0.95, Pet IoU 88.78%)</div>
  </div>
</div>

<div class="callout">
  <strong>Main Finding:</strong> End-to-end fine-tuning consistently outperformed Milestone 1's best frozen K-NN pipeline (Swin-Tiny K=5 cosine: <strong>89.92% TEST</strong>, 6.16 ms/img) across all three architectures—lifting TEST accuracy to <strong>90.87%–93.16%</strong> while simultaneously <em>reducing</em> per-image inference latency to <strong>5.26–5.69 ms/img</strong> by eliminating nearest-neighbour distance search. On dense pixel prediction, U-Net (ResNet-34) and Mask R-CNN achieved virtually identical global pet-class IoU on TEST (<strong>88.781%</strong> vs. <strong>88.778%</strong>), yet U-Net ran <strong>16&times; faster</strong> (9.15 ms/img vs. 146.75 ms/img) while Mask R-CNN delivered higher per-image mean IoU (<strong>87.95%</strong> vs. 87.33%) with tighter localization consistency.
</div>

<h2>Key Milestone 2 Highlights</h2>
<ul>
  <li><strong>Fair Classifier Comparison (Table 2.1):</strong> Under identical augmentation, AdamW, cosine LR decay, 15-epoch budget, and early stopping (patience=4), ResNet-50 led on VAL (<strong>95.52%</strong>, TEST 91.99%), while ConvNeXt-Tiny achieved the highest TEST generalization (<strong>93.16%</strong>, Macro-F1 93.00%, 5.42 ms/img). Fine-tuning Swin-Tiny improved directly over Milestone 1's frozen Swin-Tiny K-NN (+2.72% VAL, +0.95% TEST).</li>
  <li><strong>Hyper-Parameter Tuning (Table 2.4):</strong> Tuning ResNet-50 across 20 random trials over 7 hyper-parameters raised VAL accuracy from 95.52% to <strong>96.06%</strong> (Trial 13: full fine-tuning <code>frozen=0</code>, <code>lr=3.56e-4</code>, <code>wd=1.33e-2</code>, <code>bs=32</code>, <code>dropout=0.1</code>, <code>ls=0.1</code>, medium augmentation), lifting TEST accuracy to <strong>92.10%</strong> (Macro-F1 91.96%) and cutting latency to <strong>5.26 ms/img</strong>.</li>
  <li><strong>Semantic Segmentation (Table 2.2):</strong> U-Net (ResNet-34) at 256&times;256 (nearest-neighbour masks) achieved <strong>81.36% VAL / 81.20% TEST Mean IoU</strong> and <strong>93.58% TEST pixel accuracy</strong> (Pet IoU 88.78%, Background 94.18%, Border 60.63%) at 9.15 ms/img.</li>
  <li><strong>Instance Segmentation (Table 2.3):</strong> Mask R-CNN (ResNet-50 FPN v2, pet-only policy <code>trimap == 1</code>) achieved <strong>98.80% Box AP@0.5</strong>, <strong>86.48% Box AP@0.5:0.95</strong>, <strong>98.71% Mask AP@0.5</strong>, and <strong>77.72% Mask AP@0.5:0.95</strong> on TEST.</li>
</ul>

<!-- ==================== 2. DATA AND SPLITS ==================== -->
<h1 class="page-break">2. Data and Splits</h1>
<p>
  All Milestone 2 models operate on the <strong>Oxford-IIIT Pet</strong> dataset (7,349 RGB images across 37 cat and dog breeds, ~200 images/breed). Every image provides both a breed category label (<code>0..36</code>) and a pixel-level trimap mask (<code>1 = pet</code>, <code>2 = background</code>, <code>3 = border</code>). To preserve strict comparability with Milestone 1 and eliminate any possibility of data leakage, we loaded the exact locked split indices from <code>features/splits.json</code> (originally generated via <code>StratifiedShuffleSplit(test_size=0.20, random_state=42)</code> on official <code>trainval</code>) and enforced a runtime assertion verifying zero index overlap between TRAIN and VAL.
</p>

<div class="table-caption">Table 2.0: Locked Oxford-IIIT Pet Dataset Splits (Unchanged from Milestone 1)</div>
<table class="data-table">
  <thead>
    <tr><th>Split</th><th>Source</th><th>Images</th><th>Share</th><th>Role in Milestone 2</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>TRAIN</strong></td><td>Official <code>trainval</code> (80% stratified)</td><td>2,944</td><td>40.06%</td><td>Gradient updates for all classifiers, U-Net, and Mask R-CNN</td></tr>
    <tr><td><strong>VAL</strong></td><td>Official <code>trainval</code> (20% stratified)</td><td>736</td><td>10.01%</td><td>Early stopping, trial selection, LR/epoch selection, 20-trial HP search</td></tr>
    <tr><td><strong>TEST</strong></td><td>Official <code>test</code> (untouched)</td><td>3,669</td><td>49.93%</td><td>Single-pass final evaluation of locked VAL winners only</td></tr>
    <tr><td><strong>Total</strong></td><td>Oxford-IIIT Pet (37 breeds)</td><td><strong>7,349</strong></td><td><strong>100.00%</strong></td><td>Verified zero overlap via <code>load_splits()</code> assertion</td></tr>
  </tbody>
</table>

<h2>Task-Specific Target Preparation</h2>
<ul>
  <li><strong>Classification (224&times;224):</strong> RGB images resized to 224&times;224 and ImageNet-normalized (<code>mean=(0.485,0.456,0.406)</code>, <code>std=(0.229,0.224,0.225)</code>). Three augmentation strengths were implemented in <code>src/m2_datasets.py</code>: <em>light</em> (RandomResizedCrop 0.85–1.0 + HFlip), <em>medium</em> (RRC 0.75–1.0 + HFlip + ColorJitter 0.2 + Rotation &plusmn;15&deg;), and <em>strong</em> (RRC 0.65–1.0 + HFlip + ColorJitter 0.3 + RandAugment).</li>
  <li><strong>Semantic Segmentation (256&times;256):</strong> RGB images resized with bilinear interpolation; trimap masks resized strictly with <strong>nearest-neighbour interpolation</strong> (<code>InterpolationMode.NEAREST</code>) so integer class IDs are never corrupted by fractional blending, then remapped <code>{{1,2,3}} &rarr; {{0: pet, 1: background, 2: border}}</code> for PyTorch <code>CrossEntropyLoss</code>. Joint random horizontal flip was applied on TRAIN only.</li>
  <li><strong>Instance Segmentation (256&times;256, Pet-Only Policy):</strong> To ensure an exact 1-to-1 comparison with Semantic Segmentation's pet class, we explicitly defined the binary instance mask as <strong>pet pixels only (<code>trimap == 1</code>, excluding border pixels)</strong>. Each tight bounding box <code>[x_min, y_min, x_max, y_max]</code> is computed directly from the nonzero mask coordinates, with label <code>1 = pet</code> (single foreground class plus background <code>0</code>).</li>
</ul>

<!-- ==================== 3. METHODS ==================== -->
<h1>3. Methods</h1>
<p>
  Every training and evaluation loop was implemented from scratch in PyTorch (<code>src/m2_classifiers.py</code>, <code>src/m2_hp_tuning.py</code>, <code>src/m2_semantic_seg.py</code>, <code>src/m2_instance_seg.py</code>) using automatic mixed precision (<code>torch.amp.autocast("cuda")</code> + <code>GradScaler</code>) and gradient norm clipping for numerical stability on a single NVIDIA Tesla T4 GPU.
</p>
<ul>
  <li><strong>Task 1 — Three Fine-Tuned Classifiers:</strong> We selected three architecturally distinct ImageNet-pretrained backbones from <code>timm</code>: <strong>ResNet-50</strong> (classical residual CNN), <strong>Swin-Tiny</strong> (hierarchical shifted-window Vision Transformer — identical weights to Milestone 1's frozen backbone), and <strong>ConvNeXt-Tiny</strong> (modern depthwise-separable ConvNet with 7&times;7 kernels and LayerNorm). All three shared identical <em>medium</em> augmentation, <code>CrossEntropyLoss(label_smoothing=0.1)</code>, <code>AdamW(weight_decay=1e-2)</code>, <code>CosineAnnealingLR</code>, <code>batch_size=32</code>, <code>max_epochs=15</code>, and early stopping (<code>patience=4</code> on VAL accuracy). Each model ran 4 structured trials (&le; 8 allowed): <code>lr &isin; {{1e-4, 3e-4}} &times; num_frozen_stages &isin; {{1, 2}}</code>.</li>
  <li><strong>Task 1b — Hyper-Parameter Tuning (Best Classifier Only):</strong> ResNet-50 achieved the highest Task 1 VAL accuracy (95.52%) and proceeded to a 20-trial (&le; 30 allowed) deterministic random search over <strong>7 hyper-parameters</strong>: <code>learning_rate</code> (log-uniform <code>[3e-5, 1e-3]</code>), <code>weight_decay</code> (log-uniform <code>[1e-5, 1e-1]</code>), <code>batch_size &isin; {{16,32,64}}</code>, <code>dropout &isin; {{0.0,0.1,0.2,0.3}}</code>, <code>label_smoothing &isin; {{0.0,0.05,0.1,0.15}}</code>, <code>aug_strength &isin; {{light,medium,strong}}</code>, and <code>num_frozen_stages &isin; {{0,1,2}}</code> (12-epoch budget, patience=3).</li>
  <li><strong>Task 2 — Semantic Segmentation:</strong> Pretrained <strong>U-Net (ResNet-34 encoder)</strong> via <code>segmentation_models_pytorch</code> trained with pixel-wise <code>CrossEntropyLoss</code>, <code>AdamW(wd=1e-4)</code>, and cosine schedule at <code>batch_size=16</code>. Four <code>(lr, epochs)</code> settings (<code>lr &isin; {{1e-4, 3e-4}} &times; epochs &isin; {{10, 15}}</code>) were compared on VAL via streaming confusion-matrix Mean IoU.</li>
  <li><strong>Task 3 — Instance Segmentation:</strong> COCO-pretrained <strong>Mask R-CNN (ResNet-50 FPN v2)</strong> with freshly initialized 2-class <code>FastRCNNPredictor</code> and <code>MaskRCNNPredictor</code> heads, trained with Mask R-CNN's built-in 5-component multi-task loss (RPN objectness + box regression + RoI classification + box regression + mask BCE) using <code>AdamW</code> at <code>batch_size=8</code> across 3 <code>(lr, epochs)</code> settings on VAL. Box AP and Mask AP (<code>@0.5</code> and <code>@0.5:0.95</code>) were computed with <code>torchmetrics.detection.MeanAveragePrecision</code>.</li>
</ul>

<!-- ==================== 4. NETWORK ARCHITECTURES ==================== -->
<h1 class="page-break">4. Network Architectures</h1>
<p>
  Below are block diagrams, input/output tensor dimensions, parameter counts, and layer-level freezing status for every neural network used across Milestones 1 and 2.
</p>
{build_architecture_svgs()}

<!-- ==================== 5. PROTOCOL ==================== -->
<h1>5. Experimental Protocol</h1>
<ul>
  <li><strong>Split Discipline:</strong> All gradients, BatchNorm/LayerNorm statistics, early-stopping decisions, hyper-parameter trials, and model selections used strictly <strong>TRAIN (2,944)</strong> and <strong>VAL (736)</strong>. Every locked winner checkpoint was evaluated <strong>exactly once on TEST (3,669)</strong>.</li>
  <li><strong>Reproducibility:</strong> Global seed <code>42</code> fixed across Python <code>random</code>, <code>numpy</code>, <code>torch</code>, and CUDA (<code>set_global_seed(42)</code>), with deterministic DataLoader generators and 10 offline unit tests in <code>tests/test_milestone2.py</code> verifying trimap remapping, nearest-neighbour integrity, IoU math, freeze policies, and leakage guards.</li>
  <li><strong>Hardware &amp; Time Budget:</strong> Google Colab — <code>CPU: x86_64 | GPU: NVIDIA Tesla T4 (14.6 GB VRAM)</code>. Total training time: ~86 min across all 12 Task 1 classifier trials, ~122 min across 20 Task 1b HP trials, ~30 min across 4 U-Net settings, and ~191 min across 3 Mask R-CNN settings. All scripts checkpoint per trial to CSV on Google Drive for full resumability.</li>
</ul>

<!-- ==================== 6. RESULTS ==================== -->
<h1 class="page-break">6. Results and Interpretation</h1>

<h2>6.1 Task 1: Fine-Tuned Classifiers vs. Best Milestone 1 K-NN</h2>
<div class="table-caption">Table 2.1: Three Fine-Tuned Classifiers Compared with Best Milestone 1 K-NN (37 Breeds, 224&times;224)</div>
<table class="data-table compact">
  <thead>
    <tr>
      <th>Model</th><th>Family</th><th>Best VAL Setting</th><th>VAL Acc</th><th>TEST Acc</th><th>TEST Macro-F1</th>
      <th>Total Params</th><th>Trainable Params</th><th>Size (MB)</th><th>Train (s)</th><th>Infer (ms/img)</th>
    </tr>
  </thead>
  <tbody>{t21_rows}</tbody>
</table>
<div class="interp">
  <strong>Interpretation (Table 2.1):</strong> All three fine-tuned networks substantially outperformed Milestone 1's best frozen K-NN baseline (89.92% TEST) on both validation and test sets while reducing inference latency from 6.16 ms/img down to 5.42–5.69 ms/img. ResNet-50 achieved the highest VAL accuracy (95.52%, Trial 4: <code>lr=3e-4, frozen=2</code>) and therefore advanced to Task 1b hyper-parameter tuning under our strict zero-leakage protocol. On TEST, ConvNeXt-Tiny achieved the strongest overall generalization at <strong>93.16% accuracy (93.00% Macro-F1)</strong> and the fastest Task 1 inference (5.42 ms/img), reflecting the strong inductive bias of modern 7&times;7 depthwise convolutions on medium-sized fine-grained datasets (~80 training images/breed). Direct comparison of Swin-Tiny frozen (M1: 89.92% TEST) vs. fine-tuned (M2: 90.87% TEST) confirms that adapting stages 2–4 to pet-specific fur and facial textures yields a clean +0.95% TEST gain (+2.72% VAL).
</div>

<div class="fig-block">
  <div class="fig-grid-2">
    <img src="{fig_uri('cm_m2_resnet50.png')}" alt="CM ResNet-50">
    <img src="{fig_uri('cm_m2_swin_tiny.png')}" alt="CM Swin-Tiny">
    <img src="{fig_uri('cm_m2_convnext_tiny.png')}" alt="CM ConvNeXt-Tiny">
    <img src="{fig_uri('cm_m2_hp_tuned_best.png')}" alt="CM Tuned ResNet-50">
  </div>
  <div class="fig-caption">Figure 2.1: TEST Set 37-Breed Confusion Matrices — ResNet-50 (top-left), Swin-Tiny (top-right), ConvNeXt-Tiny (bottom-left), and HP-Tuned ResNet-50 Trial 13 (bottom-right).</div>
  <div class="interp">
    <strong>Interpretation (Figure 2.1):</strong> All four confusion matrices exhibit a sharp, heavily concentrated diagonal across all 37 breeds, confirming balanced per-class precision and recall (Macro-F1 stays within 0.16% of overall accuracy in every model). Residual off-diagonal errors occur almost exclusively between visually near-identical terrier and bulldog/staffordshire pairs (e.g., American Pit Bull Terrier vs. Staffordshire Bull Terrier, Ragdoll vs. Birman cats), where fine-grained ear shape and coat patterns overlap heavily. ConvNeXt-Tiny visibly suppresses several of these off-diagonal clusters compared to Swin-Tiny and ResNet-50.
  </div>
</div>

<h2 class="page-break">6.2 Task 1b: Hyper-Parameter Random Search (ResNet-50)</h2>
<div class="table-caption">Table 2.4: 20-Trial Random Search Over 7 Hyper-Parameters on Task 1 VAL Winner (ResNet-50)</div>
<table class="data-table compact">
  <thead>
    <tr>
      <th>Trial</th><th>LR</th><th>Weight Decay</th><th>BS</th><th>Drop</th><th>Label Smooth</th><th>Aug</th><th>Frozen</th>
      <th>Best/Run Ep</th><th>VAL Acc</th><th>Time (s)</th><th>Status</th><th>TEST Acc</th><th>TEST F1</th>
    </tr>
  </thead>
  <tbody>{t24_rows}</tbody>
</table>
<div class="interp">
  <strong>Interpretation (Table 2.4):</strong> Across 20 random trials spanning 7 hyper-parameters, VAL accuracy ranged from 78.67% (Trial 7: very low <code>lr=3.5e-5</code> paired with large <code>bs=64</code> and strong augmentation, causing severe underfitting within 12 epochs) to <strong>96.06%</strong> (Trial 13: <code>lr=3.56e-4</code>, <code>wd=1.33e-2</code>, <code>bs=32</code>, <code>dropout=0.1</code>, <code>label_smoothing=0.1</code>, <code>medium</code> augmentation, <code>frozen=0</code>). Unfreezing all stages (full fine-tuning) with moderate regularization gave ResNet-50 a +0.54% VAL gain over Task 1 (95.52% &rarr; 96.06%), which translated to <strong>92.10% TEST accuracy (91.96% Macro-F1)</strong> and faster inference (5.26 ms/img) when evaluated once on TEST.
</div>

<div class="fig-block">
  <img src="{fig_uri('fig_m2_2_hp_vs_val_accuracy.png')}" alt="HP vs VAL Accuracy">
  <div class="fig-caption">Figure 2.2: Validation Accuracy vs. Each of the 7 Tuned Hyper-Parameters and Random Search Progress (ResNet-50, 20 Trials).</div>
  <div class="interp">
    <strong>Interpretation (Figure 2.2):</strong> Learning rate is clearly the dominant sensitivity factor: trials in the <code>1.2e-4</code> to <code>6.0e-4</code> band consistently exceed 94.5% VAL, whereas values below <code>6e-5</code> underfit sharply (78.7%–93.5%) and high LR with small batch size (<code>bs=16</code>, Trial 5 at <code>5.46e-4</code>) destabilizes early stopping (91.17%). Moderate batch size (<code>32</code>), non-zero weight decay (~<code>1e-2</code>), and light-to-medium augmentation produce the tightest high-accuracy cluster, while the running-best curve plateaus after Trial 13, confirming that 20 random trials effectively explored the high-performing basin.
  </div>
</div>

<h2 class="page-break">6.3 Task 2: Semantic Segmentation (U-Net ResNet-34)</h2>
<div class="table-caption">Table 2.2: Semantic Segmentation Tuning on VAL and Single-Pass TEST Evaluation (U-Net ResNet-34, 256&times;256)</div>
<table class="data-table compact">
  <thead>
    <tr>
      <th>ID</th><th>LR</th><th>Ep</th><th>VAL mIoU</th><th>VAL Pet</th><th>VAL Bg</th><th>VAL Border</th><th>VAL PixAcc</th>
      <th>Train (s)</th><th>Chosen</th><th>TEST mIoU</th><th>TEST Pet</th><th>TEST Bg</th><th>TEST Border</th><th>TEST PixAcc</th><th>Infer (ms)</th>
    </tr>
  </thead>
  <tbody>{t22_rows}</tbody>
</table>
<div class="interp">
  <strong>Interpretation (Table 2.2):</strong> Setting 3 (<code>lr=1e-4, epochs=15</code>) achieved the highest VAL Mean IoU (<strong>81.36%</strong>, pixel accuracy <strong>94.04%</strong>), consistently outperforming both 10-epoch runs and the higher <code>3e-4</code> learning rate. On TEST, Setting 3 generalized with virtually zero drop (<strong>81.20% Mean IoU</strong>, <strong>93.58% pixel accuracy</strong>) at 9.15 ms/image (24.44M params, 93.37 MB). Per-class IoU reveals the expected geometric difficulty hierarchy: background (<strong>94.18%</strong>) and pet interior (<strong>88.78%</strong>) are segmented with very high precision, whereas the thin, fuzzy pet-fur border class (<strong>60.63%</strong>) accounts for most remaining pixel errors because even a 1–2 pixel boundary shift heavily penalizes thin-region IoU.
</div>

<div class="fig-block">
  <img src="{fig_uri('fig_m2_semantic_predictions.png')}" alt="Semantic Predictions">
  <div class="fig-caption">Figure 2.3: U-Net (ResNet-34) Semantic Segmentation Predictions Side-by-Side with Ground Truth Trimaps on TEST Images.</div>
  <div class="interp">
    <strong>Interpretation (Figure 2.3):</strong> Across diverse poses, backgrounds, and coat colours, U-Net accurately reconstructs both the pet foreground (green) and the continuous surrounding border ribbon (amber), achieving per-image pet IoUs around 0.87–0.96 on typical scenes. Skip connections from early ResNet-34 layers preserve fine ear, snout, and paw contours, while minor discrepancies concentrate along wispy fur edges or shadowed legs where ground-truth border thickness varies.
  </div>
</div>

<h2 class="page-break">6.4 Task 3: Instance Segmentation (Mask R-CNN) &amp; Semantic Comparison</h2>
<div class="table-caption">Table 2.3: Instance Segmentation Tuning on VAL and Single-Pass TEST Evaluation (Mask R-CNN ResNet-50 FPN v2, Pet-Only Policy)</div>
<table class="data-table compact">
  <thead>
    <tr>
      <th>ID</th><th>LR</th><th>Ep</th><th>VAL Box AP@50</th><th>VAL Box AP</th><th>VAL Mask AP@50</th><th>VAL Mask AP</th>
      <th>Train (s)</th><th>Chosen</th><th>TEST Box AP@50</th><th>TEST Box AP</th><th>TEST Mask AP@50</th><th>TEST Mask AP</th><th>TEST Pet IoU</th><th>Infer (ms)</th>
    </tr>
  </thead>
  <tbody>{t23_rows}</tbody>
</table>

<div class="table-caption">Table 2.3b: Direct Pet-Class IoU Comparison on Identical TEST Images (N = 3,669, trimap == 1)</div>
<table class="data-table">
  <thead>
    <tr><th>Model</th><th>TEST Images</th><th>Global Pet IoU</th><th>Mean Per-Image Pet IoU</th><th>Std Per-Image Pet IoU</th></tr>
  </thead>
  <tbody>{pet_rows}</tbody>
</table>
<div class="interp">
  <strong>Interpretation (Tables 2.3 &amp; 2.3b):</strong> Setting 3 (<code>lr=1e-4, epochs=10</code>) won on VAL Mask AP@0.5:0.95 (<strong>78.61%</strong>) and achieved <strong>98.80% Box AP@0.5</strong>, <strong>86.48% Box AP@0.5:0.95</strong>, <strong>98.71% Mask AP@0.5</strong>, and <strong>77.72% Mask AP@0.5:0.95</strong> on TEST (45.88M params, 175.39 MB, 146.75 ms/img). Remarkably, when evaluated pixel-for-pixel on the exact same 3,669 TEST images against <code>trimap == 1</code>, U-Net and Mask R-CNN virtually tied in global pet IoU (<strong>88.781%</strong> vs. <strong>88.778%</strong>), while Mask R-CNN achieved a higher <em>mean per-image</em> pet IoU (<strong>87.95%</strong> vs. 87.33%) with lower variance (&plusmn;8.94% vs. &plusmn;9.43%). This reveals a classic architectural trade-off: Mask R-CNN's two-stage RPN detector reliably finds small or cluttered pets (fewer low-IoU failures), whereas U-Net's full-resolution skip connections trace slightly finer silhouettes on large pets at <strong>16&times; lower inference latency</strong> (9.15 vs. 146.75 ms/img).
</div>

<div class="fig-block">
  <img src="{fig_uri('fig_m2_semantic_vs_instance.png')}" alt="Semantic vs Instance">
  <div class="fig-caption">Figure 2.4: Direct Visual Comparison of Ground Truth Pet Mask, U-Net Semantic Prediction, and Mask R-CNN Instance Prediction + Bounding Box on Identical TEST Images.</div>
  <div class="interp">
    <strong>Interpretation (Figure 2.4):</strong> Side-by-side overlays confirm that both models localize the pet accurately (confidence scores &ge; 0.99 for Mask R-CNN). U-Net closely tracks fine protrusions such as ear tips and whiskers via high-resolution skip features, whereas Mask R-CNN predicts clean, coherent object masks inside tight bounding boxes (upsampled from 28&times;28 RoI masks), occasionally smoothing very sharp fur corners but avoiding scattered background false positives.
  </div>
</div>

<h2 class="page-break">6.5 Training Curves &amp; Cross-Milestone Accuracy vs. Cost Analysis</h2>
<div class="fig-block">
  <img src="{fig_uri('fig_m2_1_training_curves.png')}" alt="Training Curves">
  <div class="fig-caption">Figure 2.5: Training and Validation Curves for All Six Milestone 2 Models (3 Classifiers, HP-Tuned ResNet-50, U-Net Semantic Seg, and Mask R-CNN Instance Seg).</div>
  <div class="interp">
    <strong>Interpretation (Figure 2.5):</strong> All six models exhibit smooth, well-behaved convergence without divergence or severe overfitting. The three classifiers reach &gt;94% VAL accuracy within 5–8 epochs, after which cosine LR decay refines validation loss steadily until early stopping triggers. U-Net's VAL mIoU climbs smoothly from ~77% to 81.36% over 15 epochs with closely tracking train/val loss, and Mask R-CNN's multi-task loss drops sharply in the first 3 epochs while VAL Mask AP@0.5:0.95 stabilizes around 78.6% by epoch 10.
  </div>
</div>

<div class="fig-block">
  <img src="{fig_uri('fig_m2_5_accuracy_vs_cost_both_milestones.png')}" alt="Accuracy vs Cost Both Milestones">
  <div class="fig-caption">Figure 2.6: Accuracy vs. Cost Pareto Frontier Across Every Configuration of Both Milestone 1 (12 K-NN/mRMR Configs) and Milestone 2 (4 Fine-Tuned Models).</div>
  <div class="interp">
    <strong>Interpretation (Figure 2.6):</strong> Plotting all 16 classification configurations across both milestones reveals a decisive Pareto shift. In Milestone 1, handcrafted descriptors (5.2%–10.8% TEST) and SIFT BoVW (8.45%) were both slow on CPU (13.7–28.2 ms/img) and low-accuracy; only the frozen Swin-Tiny backbone reached the upper frontier (89.92% TEST, 6.16 ms/img, 21.5 MB cached features). In Milestone 2, end-to-end fine-tuning dominates the latency Pareto frontier completely: <strong>ConvNeXt-Tiny (93.16% at 5.42 ms/img)</strong> and <strong>HP-Tuned ResNet-50 (92.10% at 5.26 ms/img)</strong> achieve both higher accuracy and lower latency than every Milestone 1 method, trading higher weight storage (~90–106 MB) and one-time GPU training (~7–9 min) for superior real-time accuracy.
  </div>
</div>

<!-- ==================== 7. DISCUSSION ==================== -->
<h1 class="page-break">7. Discussion</h1>
<h2>What Worked Well and Why</h2>
<ul>
  <li><strong>End-to-End Fine-Tuning Over Frozen K-NN:</strong> Adapting upper backbone layers to fine-grained breed cues (coat texture, muzzle geometry, ear posture) outperformed Milestone 1's frozen Swin-Tiny K-NN across every architecture while removing the O(N) K-NN lookup overhead.</li>
  <li><strong>Modern ConvNet Inductive Bias (ConvNeXt-Tiny):</strong> With ~80 training images per breed, ConvNeXt-Tiny's 7&times;7 depthwise convolutions and hierarchical inductive bias generalized best on TEST (93.16%), slightly outperforming Swin-Tiny (90.87%) which typically benefits from even larger fine-tuning datasets.</li>
  <li><strong>Pretrained Encoder-Decoder vs. Two-Stage Instance Detection:</strong> Both U-Net (ResNet-34) and Mask R-CNN reached ~88.8% global pet IoU. U-Net is the clear choice when real-time pixel segmentation and explicit border delineation are needed (9.15 ms/img), while Mask R-CNN is essential whenever individual pet instances, bounding boxes, and confidence scores are required (146.75 ms/img).</li>
</ul>

<h2>What Did Not Work as Well &amp; Limitations</h2>
<ul>
  <li><strong>VAL-to-TEST Selection Variance:</strong> ResNet-50 edged out ConvNeXt-Tiny on the 736-image VAL split (95.52% vs. 94.84%), so our leakage-free protocol correctly sent ResNet-50 to HP tuning even though ConvNeXt-Tiny ultimately generalized higher on the 3,669-image TEST set (93.16% vs. 92.10%). With 736 validation images (~20/breed), a &plusmn;0.7% accuracy swing corresponds to only ~5 images.</li>
  <li><strong>Trimap Border Class Ambiguity:</strong> Semantic border IoU (60.63%) lags behind pet (88.78%) and background (94.18%) because the 3–5 pixel fur boundary is inherently ambiguous and suffers from class imbalance; a combined Cross-Entropy + Dice or focal boundary loss could improve border IoU further.</li>
  <li><strong>Single-Instance Dataset Constraint:</strong> Oxford-IIIT Pet images predominantly contain a single centred pet, so Mask R-CNN's multi-instance separation capability (e.g., overlapping pets) is not heavily stress-tested by this benchmark.</li>
  <li><strong>Low-LR / Large-Batch Underfitting:</strong> In Task 1b Trial 7 (<code>lr=3.5e-5, bs=64</code>, strong augmentation), 12 epochs were insufficient for convergence (78.67% VAL), underscoring the importance of scaling learning rate with batch size.</li>
</ul>

<!-- ==================== 8. INDIVIDUAL CONTRIBUTIONS ==================== -->
<h1>8. Individual Contributions</h1>
<p>The team divided Milestone 2 into five distinct, integrated engineering modules so every member owned end-to-end design, implementation, experimentation, and verification of their assigned component:</p>
<table class="data-table">
  <thead>
    <tr><th>Team Member</th><th>Student ID</th><th>Assigned Module &amp; Files</th><th>Key Contributions</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Ramy Ahmed Alloush</strong></td><td><code>22P0086</code></td>
      <td>Data Pipeline, Tests &amp; Pareto Analysis<br/><code>m2_datasets.py</code>, <code>test_milestone2.py</code>, <code>m2_plots.py</code>, <code>milestone2_demo.ipynb</code></td>
      <td>Locked M1 split loader with leakage assertions, classification/semantic/instance datasets, nearest-neighbour mask pipeline, 10 offline pytest unit tests, cross-milestone Accuracy vs. Cost plots, and fast Table 2.1 demo notebook.</td>
    </tr>
    <tr>
      <td><strong>Mohamed Hamdy</strong></td><td><code>21P0120</code></td>
      <td>Task 1: Fine-Tuned Classifiers<br/><code>m2_classifiers.py</code>, Table 2.1</td>
      <td>Implemented from-scratch AMP training/eval loops, stage-freezing policy across ResNet-50, Swin-Tiny, and ConvNeXt-Tiny, 12 fair-comparison trials, confusion matrices, and M1 K-NN baseline integration.</td>
    </tr>
    <tr>
      <td><strong>Mohamed Almonady</strong></td><td><code>22P0203</code></td>
      <td>Task 1b: HP Random Search<br/><code>m2_hp_tuning.py</code>, Table 2.4</td>
      <td>Designed the 7-hyper-parameter random search space, executed all 20 resumable trials on ResNet-50, analyzed sensitivity curves (Figure 2.2), and ran single-pass TEST evaluation on Trial 13 winner.</td>
    </tr>
    <tr>
      <td><strong>Seif Mostafa</strong></td><td><code>22P0261</code></td>
      <td>Task 2: Semantic Segmentation<br/><code>m2_semantic_seg.py</code>, Table 2.2</td>
      <td>Built pretrained U-Net (ResNet-34) 3-class trimap pipeline, streaming confusion-matrix IoU &amp; pixel accuracy evaluator, 4 LR/epoch settings on VAL, visual GT/prediction plots, and packed TEST pet masks.</td>
    </tr>
    <tr>
      <td><strong>Marwan Ali</strong></td><td><code>22P0115</code></td>
      <td>Task 3: Instance Segmentation<br/><code>m2_instance_seg.py</code>, Table 2.3</td>
      <td>Fine-tuned COCO Mask R-CNN (ResNet-50 FPN v2) with pet-only target policy, multi-task training loop, torchmetrics Box/Mask AP evaluation, and head-to-head 3,669-image pet IoU comparison vs. U-Net.</td>
    </tr>
  </tbody>
</table>

<!-- ==================== 9. CODE REPOSITORY & ARTIFACTS LINKS ==================== -->
<h1>9. Code Repository &amp; Project Artifacts</h1>
<p>All source code, unit tests, Colab stage runners, demonstration notebook, cached features, trained model checkpoints, CSV tables, and high-resolution figures are publicly accessible at the links below:</p>
<div class="callout" style="margin-top:8px;">
  <ul style="margin:4px 0 4px 18px;">
    <li><strong>GitHub Repository (Source Code, Tests, Results &amp; Report):</strong><br/>
      <a href="https://github.com/ramyalloush/cse480-machine-vision-milestone2" style="color:#1d4ed8; text-decoration:underline; font-family:Consolas, monospace;">https://github.com/ramyalloush/cse480-machine-vision-milestone2</a>
    </li>
    <li><strong>Milestone 2 Final Release Tag (<code>m2-final</code>):</strong><br/>
      <a href="https://github.com/ramyalloush/cse480-machine-vision-milestone2/tree/m2-final" style="color:#1d4ed8; text-decoration:underline; font-family:Consolas, monospace;">https://github.com/ramyalloush/cse480-machine-vision-milestone2/tree/m2-final</a>
    </li>
    <li><strong>Fast Demonstration Notebook (Reproduces Table 2.1 in ~1–2 Minutes):</strong><br/>
      <a href="https://github.com/ramyalloush/cse480-machine-vision-milestone2/blob/main/notebooks/milestone2_demo.ipynb" style="color:#1d4ed8; text-decoration:underline; font-family:Consolas, monospace;">https://github.com/ramyalloush/cse480-machine-vision-milestone2/blob/main/notebooks/milestone2_demo.ipynb</a>
    </li>
    <li><strong>Google Drive Project Folder (<code>cse480_mv_project</code> — Code, Locked Splits, Checkpoints &amp; Results):</strong><br/>
      <a href="https://drive.google.com/drive/folders/14UWq4_mq7BfEew9dEpfqGFThnr8sE3NL" style="color:#1d4ed8; text-decoration:underline; font-family:Consolas, monospace;">https://drive.google.com/drive/folders/14UWq4_mq7BfEew9dEpfqGFThnr8sE3NL</a>
    </li>
  </ul>
</div>

</body>
</html>
"""
    return html


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORT_DIR / "Milestone_2_Official_Report.html"
    pdf_path = REPORT_DIR / "Milestone_2_Official_Report.pdf"

    html = build_html()
    html_path.write_text(html, encoding="utf-8")
    print(f"Wrote {html_path}")

    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    cmd = [
        edge,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f"Compiled PDF: {pdf_path} ({pdf_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
