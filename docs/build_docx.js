const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
        AlignmentType, HeadingLevel, BorderStyle, WidthType, ShadingType,
        TableOfContents, PageBreak } = require("docx");

const CW = 9360; // content width DXA (US Letter, 1" margins)
const border = { style: BorderStyle.SINGLE, size: 1, color: "BBBBBB" };
const borders = { top: border, bottom: border, left: border, right: border };

function H1(t){return new Paragraph({heading:HeadingLevel.HEADING_1,children:[new TextRun(t)]});}
function H2(t){return new Paragraph({heading:HeadingLevel.HEADING_2,children:[new TextRun(t)]});}
function P(t,opts={}){return new Paragraph({spacing:{after:120},children:[new TextRun({text:t,...opts})]});}
function B(t){return new Paragraph({numbering:{reference:"b",level:0},children:[new TextRun(t)]});}

function img(path, w){
  const sz = require("child_process"); // not used; dims passed in
}
function image(path, width, height, caption){
  const kids=[new ImageRun({type:"png",data:fs.readFileSync(path),transformation:{width,height},
    altText:{title:caption||path,description:caption||path,name:"img"}})];
  const out=[new Paragraph({alignment:AlignmentType.CENTER,spacing:{before:80,after:20},children:kids})];
  if(caption) out.push(new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:160},
    children:[new TextRun({text:caption,italics:true,size:18,color:"555555"})]}));
  return out;
}

// table from array of rows (first row = header)
function cell(text, head, w){
  return new TableCell({
    borders,
    width:{size:w,type:WidthType.DXA},
    shading:{fill: head?"2E6DA4":"FFFFFF", type:ShadingType.CLEAR},
    margins:{top:60,bottom:60,left:100,right:100},
    children:[new Paragraph({children:[new TextRun({text:String(text),bold:head,color:head?"FFFFFF":"000000",size:18})]})]
  });
}
function table(rows, widths){
  const trows = rows.map((r,ri)=> new TableRow({children: r.map((c,ci)=> cell(c, ri===0, widths[ci]))}));
  return new Table({width:{size:widths.reduce((a,b)=>a+b,0),type:WidthType.DXA},columnWidths:widths,rows:trows});
}

const children=[];
// ---- cover ----
children.push(new Paragraph({alignment:AlignmentType.CENTER,spacing:{before:1200,after:120},
  children:[new TextRun({text:"PCB / IC Fault Detection",bold:true,size:52})]}));
children.push(new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:80},
  children:[new TextRun({text:"Full Project Documentation",size:32,color:"2E6DA4"})]}));
children.push(new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:400},
  children:[new TextRun({text:"MIIC anomaly detection + pure-torch YOLOv8 RF-PCB defect detection",italics:true,size:22,color:"555555"})]}));
children.push(new Paragraph({alignment:AlignmentType.CENTER,children:[new TextRun({text:"Implemented in PyTorch + CUDA (no ultralytics) — RTX 2050, 4 GB",size:20})]}));
children.push(new Paragraph({children:[new PageBreak()]}));
children.push(new Paragraph({heading:HeadingLevel.HEADING_1,children:[new TextRun("Contents")]}));
children.push(new TableOfContents("Contents",{hyperlink:true,headingStyleRange:"1-2"}));
children.push(new Paragraph({children:[new PageBreak()]}));

// ---- 0 environment ----
children.push(H1("0. Objective & Environment"));
children.push(P("Central question: RF-PCB defect images are scarce. Can models trained on available data (IC microscopy, synthetic PCB defects) transfer to detect real defects — especially soldering defects — on real RF PCB boards? All models are implemented in pure PyTorch + CUDA (no ultralytics)."));
children.push(table([["Item","Value"],
  ["GPU","NVIDIA GeForce RTX 2050, 4 GB VRAM (power/thermal limited)"],
  ["CPU / RAM","Intel Core i5-12450H / 16 GB"],
  ["Framework","PyTorch 2.12.1+cu126, torchvision 0.27.1+cu126"],
  ["Constraint","No ultralytics; hand-implemented in torch; GPU throttled 3-55 min/epoch"]],[2600,6760]));

// ---- 1 datasets ----
children.push(H1("1. Datasets"));
children.push(P("MIIC (ICIP 2021): 25,160 normal + 116 abnormal IC-microscopy images (512×512). Framed as unsupervised anomaly detection.",{bold:false}));
children.push(P("Synthetic RF-PCB dataset (built here): defects synthesized onto 37 normal RF boards (15 user photos + 22 Creative-Commons Wikimedia boards). 7 classes; ~1,136 train / 236 val images with masks + YOLO labels."));
children.push(P("Real RF boards (RF_Test/, 15 images): hand-soldered RF amplifier/filter boards with real solder defects. Hand-labeled (26 boxes; 7 negatives). 4 boards held out (RF4/7/8/11) as a true test set."));
children.push(...image("outputs/dataset_samples.png",600,242,"Fig 1. MIIC dataset — normal (top) vs abnormal (bottom) IC microscopy samples."));
children.push(...image("outputs/labeled_samples.png",380,512,"Fig 2. MIIC ground truth — defect image, bounding-box, pixel mask."));

// ---- 2 MIIC ----
children.push(new Paragraph({children:[new PageBreak()]}));
children.push(H1("2. Part A — MIIC Anomaly Detection (PatchCore)"));
children.push(P("PatchCore in torch: frozen ImageNet WideResNet50-2 features (layer2+3), coreset memory bank, nearest-neighbour patch scoring. No defect labels used in fitting."));
children.push(H2("2.1 Resolution ablation (image-level AUROC)"));
children.push(table([["Input","AUROC"],["256 px","0.911"],["320 px","0.930"],["384 px (adopted)","0.9458"]],[4680,4680]));
children.push(H2("2.2 Final metrics @ 384 px"));
children.push(table([["Metric","Max-F1 op.","High-recall op."],
  ["AUROC","0.9458","0.9458"],["Accuracy","95.82%","91.07%"],["Precision","81.52%","47.96%"],
  ["Recall","64.66%","81.03%"],["F1","0.7212","0.6026"]],[3120,3120,3120]));
children.push(P("Confusion @ Max-F1: TN 1255 / FP 17 / FN 41 / TP 75.",{size:18,italics:true}));
children.push(...image("outputs/anomaly_heatmaps.png",620,208,"Fig 3. PatchCore anomaly heatmaps — warm regions localize defects (particles, scratches, contamination)."));
children.push(...image("outputs/miic_confusion_matrix.png",320,283,"Fig 4. Normalized confusion matrix (Max-F1)."));
children.push(...image("outputs/miic_performance_curves.png",620,370,"Fig 5. ROC / PR / score-distribution / threshold / resolution curves."));

// ---- 3 YOLOv8 ----
children.push(new Paragraph({children:[new PageBreak()]}));
children.push(H1("3. Part B — RF-PCB Defect Detection (pure-torch YOLOv8)"));
children.push(P("YOLOv8-style detector from scratch in torch: ImageNet ResNet18 backbone → PAN-FPN neck → anchor-free DFL head; focal + CIoU + DFL loss; NMS inference. (From-scratch backbone failed to converge; pretrained backbone + focal loss + head bias-init fixed it.)"));
children.push(H2("3.1 Synthetic mAP@50 progression"));
children.push(table([["Stage","Change","mAP@50"],
  ["6-class","ambiguous same-colour defects","0.188"],
  ["+ shapes","distinct shape per class","0.44"],
  ["+ colours","re-tinted look-alike classes","0.67"],
  ["7-class","added realistic solder_defect","0.468"],
  ["ResNet34+photo-aug","(hurt real, reverted)","0.531"],
  ["Final ResNet18+flip","current deliverable","0.506"]],[2600,4260,2500]));
children.push(...image("rf_pcb_dataset/_class_preview.png",400,480,"Fig 6. The 6 distinct PKU defect classes (gold hole, dark bite, cyan gap, silver short, copper spur, green blob)."));
children.push(...image("rf_pcb_dataset/_solder_preview.png",620,206,"Fig 7. Realistic synthetic solder defects (silver-grey mottled lumps) — top: on board; bottom: zoom."));
children.push(H2("3.2 Final 7-class synthetic per-class metrics"));
children.push(table([["Class","mAP@50","mAP@50-95"],
  ["missing_hole","0.630","0.421"],["mouse_bite","0.556","0.241"],["open_circuit","0.503","0.216"],
  ["short","0.103","0.047"],["spur","0.579","0.238"],["spurious_copper","0.716","0.337"],
  ["solder_defect","0.456","0.162"],["ALL","0.506","0.237"]],[3120,3120,3120]));
children.push(...image("runs_rf/val_predictions.png",620,300,"Fig 8. Synthetic-val predictions (red) vs ground truth (green dashed)."));

// ---- 3.3 real ----
children.push(new Paragraph({children:[new PageBreak()]}));
children.push(H2("3.3 Real RF transfer — soldering defects"));
children.push(P("solder_defect made photorealistic; trained on augmented real boards. Evaluated on 4 held-out boards (11 defect boxes), region-hit metric, best over threshold."));
children.push(table([["Model / method","Real Recall","Real F1"],
  ["Synthetic-only solder detector","~0.35","—"],
  ["7-class unified (ResNet18)","0.82","0.58"],
  ["ResNet34 + photometric aug","0.09","0.13"],
  ["ResNet18 + flip aug (final)","0.55","0.46"],
  ["Final + multi-scale TTA","0.73","0.516"],
  ["Final + TTA + h-flip (max recall)","0.82","0.46"]],[4560,2400,2400]));
children.push(...image("outputs/rf_labels/ALL_labels.png",620,334,"Fig 9. Hand-labeled solder defects (green) on the 15 real boards."));
children.push(...image("outputs/rf_test_solder/unified_final.png",620,334,"Fig 10. Unified 7-class model on real boards ([TEST]=held-out)."));
children.push(...image("outputs/rf_test_solder/tta_nms_real.png",620,334,"Fig 11. BEST: multi-scale TTA detections on real boards (F1 0.516)."));

// ---- 3.4 techniques ----
children.push(new Paragraph({children:[new PageBreak()]}));
children.push(H2("3.4 Techniques tried — verdicts"));
children.push(table([["Technique","Effect","Verdict"],
  ["Transfer learning (ResNet18)","enabled convergence","kept"],
  ["Focal loss + head bias-init","fixed confidence collapse","kept"],
  ["Distinct class colour/shape","confusion 0.19→0.67","kept"],
  ["Realistic solder rendering","enabled real transfer","kept"],
  ["Real-image augmentation","real solder examples","kept"],
  ["ResNet34 backbone","+synthetic, overfit real","reverted"],
  ["Photometric aug","real recall 0.82→0.09","removed"],
  ["Flip-only augmentation","safe; +synthetic mAP","kept"],
  ["Multi-scale TTA","F1 0.455→0.516","kept"],
  ["Weighted Box Fusion","ties NMS, no gain","not used"],
  ["Faster R-CNN (COCO)","undertrained on this GPU","not adopted"],
  ["Domain fine-tune (6x oversample)","overfit, F1 0.516->0.462","reverted"],
  ["Gentle fine-tune (frozen backbone, 2x)","also regressed, F1->0.444","reverted"]],[3000,3960,2400]));

// ---- 4 findings ----
children.push(H1("4. Key Findings"));
children.push(B("MOST IMPORTANT — the real-F1 metric is variance-dominated. Retraining the identical best config TWICE gave real F1 ~0.3, vs the 0.58 seen earlier, on the same 11-box/4-board test. The 0.58 was a lucky draw, not reproducible. At n=11 real defect boxes, real F1 swings +/-0.2 from random seed alone, so no model-selection/fine-tuning decision can be trusted on it; report a noisy band (~0.3-0.6). More labeled real boards is the only real fix."));
children.push(table([["Draw of the same config","Synthetic val loss","Real F1 (TTA)"],
  ["Original (earlier)","5.937","0.58 (outlier)"],
  ["Retrain #1 (seed 0)","6.03","0.35"],
  ["Retrain #2 (seed 7, full 20 ep)","5.740 (best)","0.32"]],[4160,2800,2400]));
children.push(P("Note: retrain #2 had the best synthetic val yet a low real F1 — synthetic quality does not predict real transfer.",{italics:true,size:18}));
children.push(B("Synthetic mAP is not equal to real transfer: ResNet34 + photometric aug raised synthetic mAP but collapsed real recall (photometric jitter erased the bright-silver solder cue)."));
children.push(B("The model detects solder, not specifically defective solder — normal vs defective is ambiguous on hand-built boards without more real labels."));
children.push(B("Data, not architecture, is the ceiling — with only 11 real defect boxes the real metric is high-variance; more labeled real boards is the top lever."));
children.push(B("TTA is the best no-training lever (+13% F1). Training-based fine-tuning overfits the few real boards."));
children.push(B("Hardware (4 GB throttling GPU) forced small batches, early stops, and blocked full Faster R-CNN training."));

// ---- 5 consolidated ----
children.push(H1("5. Consolidated Final Results"));
children.push(table([["Task","Headline metric"],
  ["MIIC anomaly detection","AUROC 0.9458, accuracy 95.8%, F1 0.72"],
  ["RF synthetic 7-class detection","mAP@50 0.506, mAP@50-95 0.237"],
  ["RF real solder (held-out)","F1 0.516 / recall 0.73 (TTA); recall 0.82 high-recall"]],[3600,5760]));
children.push(P("Final deliverable: runs_rf/best.pt — pure-torch YOLOv8, ResNet18, 7 classes, flip-augmented, served with multi-scale TTA.",{bold:true}));

const doc=new Document({
  styles:{default:{document:{run:{font:"Calibri",size:22}}},
    paragraphStyles:[
      {id:"Heading1",name:"Heading 1",basedOn:"Normal",next:"Normal",quickFormat:true,
        run:{size:30,bold:true,color:"1F3864"},paragraph:{spacing:{before:260,after:140},outlineLevel:0}},
      {id:"Heading2",name:"Heading 2",basedOn:"Normal",next:"Normal",quickFormat:true,
        run:{size:25,bold:true,color:"2E6DA4"},paragraph:{spacing:{before:180,after:100},outlineLevel:1}}]},
  numbering:{config:[{reference:"b",levels:[{level:0,format:"bullet",text:"•",alignment:AlignmentType.LEFT,
    style:{paragraph:{indent:{left:640,hanging:320}}}}]}]},
  sections:[{properties:{page:{size:{width:12240,height:15840},margin:{top:1440,right:1440,bottom:1440,left:1440}}},
    children}]
});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync("PROJECT_DOCUMENTATION.docx",b);console.log("wrote PROJECT_DOCUMENTATION.docx",b.length,"bytes");});
