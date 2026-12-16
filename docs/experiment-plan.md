# Kế hoạch thực nghiệm

Tài liệu đi kèm [`project-spec.md`](project-spec.md). Tài liệu này chốt giao thức *trước khi* có
bất kỳ model nào, để kết quả không thể bị diễn giải theo kiểu "thấy kết quả rồi mới đặt luật".

## 0. Chính sách split và đánh giá (đóng băng)

| tập con | nguồn | số lượng | lỗi | dùng để |
|---|---|---|---|---|
| fit (`train.txt`) | official train trừ validation | 1.981 | 209 | cập nhật gradient |
| validation (`val.txt`) | official train, mẫu stratified, seed 42 | 350 | 37 | chọn model, chọn ngưỡng, ablation |
| test (`test.txt`) | official test, giữ nguyên | 1.004 | 110 | chỉ báo cáo cuối cùng |

Quy tắc:

1. Official test split không bao giờ được dùng để train, early stopping, chọn ngưỡng hay chọn
   kiến trúc. Mỗi họ model chỉ được đánh giá cuối cùng một lần.
2. Mọi ngưỡng quyết định được chọn trên validation và đóng băng trước khi chạm test.
3. Validation split được tạo bằng stratification theo nhãn. Kiểm tra ảnh gần trùng
   (32×32 grayscale, cosine ≥ 0,95) **không** tìm thấy nhóm trùng nào, nên grouping hiện là no-op;
   code vẫn được giữ trong `src/indvis/splits.py` để luận điểm này được kiểm tra lại chứ không
   phải giả định.
4. Mọi run ghi lại: đường dẫn + hash config, git commit, seed, hash split manifest, thiết bị,
   thời gian chạy.
5. Số liệu báo cáo do script sinh ra và lưu dưới `reports/experiments/`, không bao giờ gõ tay.

Validation nhỏ (350 ảnh, 37 mẫu dương): một split val đơn lẻ có thể dao động vài điểm F1. Giảm
nhẹ: 3 seed mỗi cấu hình, báo cáo trung bình ± độ lệch chuẩn, coi khác biệt nhỏ hơn độ tán của
seed là nhiễu. Nếu phương sai quá khó kiểm soát, chuyển sang 5-fold cross-validation *trên
training pool* (các fold val xoay vòng, test vẫn đóng băng) — quyết định trước, không quyết định
sau khi đã thấy kết quả.

## 1. Task A — phân loại lỗi nhị phân (PASS/FAIL)

Đầu vào: toàn ảnh được resize về kích thước cố định nhưng giữ tỉ lệ khung (ảnh là panel
~230×640; resize thành hình vuông sẽ làm biến dạng hình học vốn định nghĩa một vết xước). Kích
thước resize chính xác là một hyperparameter nhưng phải giống nhau giữa lúc train và lúc đánh giá
của cùng một model.

### Ma trận thí nghiệm

| id | model | mục đích | biến chính |
|---|---|---|---|
| A0 | dự đoán hằng (luôn PASS) | sàn: cho thấy vì sao accuracy vô nghĩa | — |
| A1 | CNN nhỏ từ đầu (4 khối conv) | có thực sự cần transfer learning? | — |
| A2 | ResNet-18, trọng số ImageNet | baseline chính | resize 224×640 vs 224×224 |
| A3 | A2 + augmentation | augmentation có giúp khi chỉ có 209 mẫu dương? | hflip, xoay nhẹ, brightness/contrast, random crop |
| A4 | A2 + trọng số loss | xử lý mất cân bằng | BCE vs BCE(pos_weight) vs focal |
| A5 | A2/A3 + nghiên cứu ngưỡng | điểm vận hành | quét ngưỡng trên val, F1 và recall@FPR |
| A6 | ensemble / TTA (tùy chọn) | khoảng cách còn lại có phải do phương sai model? | 3 seed, hflip TTA |

### Quyết định cố định

* Loss: binary cross-entropy với logits (các lựa chọn khác chỉ được thử ở A4).
* Optimizer: AdamW, cosine schedule; learning rate được chọn trên validation cho từng họ model.
* Early stopping trên validation PR-AUC, patience ghi trong config.
* Metric báo cáo: PR-AUC, ROC-AUC, F1 tại ngưỡng chọn trên val, recall tại FPR ≤ 1% / 5%,
  confusion matrix, bootstrap 95% CI trên test set.
* Augmentation không được phá tính vật lý: xoay mạnh và lật dọc làm thay đổi hình dạng của
  "một vết xước". Mọi augmentation đều được biện luận trong ghi chú run, không thêm mặc định.

## 2. Task B — phân vùng lỗi (định vị)

Đầu vào: ảnh nguyên độ phân giải (hoặc giảm độ phân giải 0,5× có ghi chép rõ, khi đó được đánh
giá như một ablation về độ phân giải phân vùng chứ không phải chi tiết phụ). Đầu ra: một logit
mỗi pixel.

### Ma trận thí nghiệm

| id | model | mục đích | biến chính |
|---|---|---|---|
| B0 | dự đoán mask trung bình | sàn: "luôn đoán một vết cố định" đạt bao nhiêu? | — |
| B1 | U-Net nhỏ, từ đầu | kiến trúc một mình có đủ không? | — |
| B2 | U-Net + encoder ResNet-18 pretrained | baseline chính | độ sâu encoder |
| B3 | B2 + loss/mất cân bằng | lỗi rất nhỏ so với nền | BCE+Dice vs chỉ Dice vs BCE có pos_weight |
| B4 | B2 + độ phân giải | giảm độ phân giải có phá lỗi mỏng không? | 1,0× vs 0,5× |
| B5 | B2 + nghiên cứu ngưỡng | điểm vận hành pixel | quét trên val, chọn theo Dice rồi kiểm tra ở précision cao |

### Quyết định cố định

* Lỗi rất nhỏ: diện tích lỗi median ~1,5% panel, nhỏ nhất quan sát được 23 px. Pixel accuracy bị
  cấm làm metric chính.
* Mask được nhị phân hoá tại > 127 để train/đánh giá; ngưỡng dự đoán là một hyperparameter được báo cáo.
* Metric mức vùng được tính bằng connected components trên mask dự đoán tại ngưỡng đã chọn, ghép
  với các thành phần ground truth tại IoU ≥ 0,1 / 0,3.
* Được đánh giá trên hình học mask gốc khi model xuất ở độ phân giải đầy đủ; mọi phép upsampling
  dùng để chấm điểm đều được nêu rõ.

## 3. Giao thức phân tích chung

1. **Chọn ngưỡng.** Với mỗi model, quét ngưỡng trên validation và chọn theo tiêu chí chính nêu
   trong đặc tả (F1 cho T1; Dice cho T2). Đóng băng. Sau đó mới đánh giá test.
2. **Bất định.** Bootstrap 1.000 lần trên test set cho mọi metric đầu bảng; báo cáo khoảng phân
   vị 2,5–97,5.
3. **Phân tích lỗi.** Xem các false-negative và false-positive tại ngưỡng đã chọn; chia nhóm theo
   diện tích lỗi (nhỏ/trung bình/lớn) và theo độ tương phản của lỗi. Viết ra kiểu lỗi chiếm ưu thế
   trước khi cố gắng sửa nó.
4. **Kỷ luật so sánh.** So sánh các model trên cùng split, cùng resize, cùng chính sách ngưỡng.
   Model thắng nhờ đổi tiền xử lý được báo cáo là ablation tiền xử lý, không phải thắng kiến trúc.
5. **Kết quả âm tính là kết quả.** Nếu một cấu hình kém hơn và hiểu được lý do, nó được ghi vào
   ghi chú run kèm bằng chứng.

## 4. Checklist tái lập (mỗi run)

- [ ] file config đã commit dưới `configs/`, kèm hash trong bản ghi kết quả
- [ ] git commit hash được ghi lại
- [ ] hash split manifest được ghi lại (`data/splits/splits.json`)
- [ ] seed cố định (Python, NumPy, PyTorch; ghi chú về tính tất định của CUDA)
- [ ] resize / chuẩn hoá / augmentation được ghi lại
- [ ] thiết bị và thời gian chạy được ghi lại
- [ ] metrics JSON do script đánh giá ghi ra, không gõ tay
- [ ] figure được sinh lại từ prediction đã lưu, không phải từ trạng thái notebook

## 5. Ngân sách thời gian (~40 giờ)

| milestone | công việc | giờ |
|---|---|---|
| M1 | thiết lập, đặc tả, kế hoạch, audit, splits, tests | 6 |
| M2 | phân loại: A0–A5, nghiên cứu ngưỡng, viết báo cáo | 9 |
| M3 | phân vùng: B0–B5, gallery overlay, viết báo cáo | 11 |
| M4 | tối ưu: export, độ trễ, đánh đổi accuracy/độ trễ | 6 |
| M5 | dịch vụ suy luận + smoke test | 5 |
| M6 | báo cáo cuối, kết quả âm tính, hồi tưởng | 3 |

Phần đệm cố ý rất mỏng: nếu một milestone vượt thời gian, cắt phạm vi (bớt ablation), không cắt
chuẩn báo cáo.

## 6. Mẫu báo cáo (mỗi thí nghiệm)

```
## <id> <tên>
Config: configs/<file>.yaml (tiền tố sha256)   Commit: <hash>   Seed(s): <n>
Split: data/splits (val seed 42)                Thiết bị: <gpu>  Thời gian chạy: <hh:mm>
Tiền xử lý: <resize, chuẩn hoá, augmentation>

Validation: <bảng metric tại ngưỡng đã chọn>
Test (đánh giá một lần): <bảng metric + bootstrap CI>
Phân tích lỗi: <kiểu lỗi chiếm ưu thế, ví dụ>
Quyết định: <chấp nhận / loại / xem lại, và vì sao>
```

## 7. Rõ ràng những gì không làm ở M2/M3

* Không test-time training, không pseudo-labelling trên test.
* Không tìm kiếm kiến trúc ngoài ma trận đã liệt kê (ngân sách thời gian là 40 giờ).
* Không tuyên bố sẵn sàng triển khai trước M5, và không có con số độ trễ trước khi đo thực tế.
