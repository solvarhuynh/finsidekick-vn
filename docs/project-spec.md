# Hệ thống kiểm tra hình ảnh công nghiệp — Đặc tả dự án

Phiên bản 1.0 · Milestone 1 · bộ dữ liệu: KolektorSDD2.

## 1. Bài toán sản phẩm

Một dây chuyền sản xuất chi tiết kim loại. Một số chi tiết có lỗi bề mặt (vết xước, đốm, nứt
bề mặt nhỏ). Hiện nay việc kiểm tra làm bằng tay: chậm, gây mỏi mắt và không nhất quán giữa
các công nhân và ca làm việc. Mục tiêu sản phẩm là một dịch vụ kiểm tra hình ảnh có thể lặp lại,
với mỗi chi tiết trả về:

1. **PASS / FAIL** — quyết định mà dây chuyền thực sự cần, và
2. **mask theo pixel** chỉ ra vùng gây lỗi — thứ công nhân cần để xác nhận hoặc ghi đè quyết định,
   và là thứ khiến các ca lỗi có thể kiểm toán thay vì một hộp đen.

Bộ dữ liệu đóng vai một dây chuyền thật: một camera, chiếu sáng cố định, một họ chi tiết, ảnh
được cắt đúng vùng quan tâm (~230 × 640 px). Miền chuyển sang một dây chuyền khác nằm ngoài
phạm vi.

## 2. Mục tiêu ML

Hai task trên cùng dữ liệu. Chúng được tách riêng vì chi phí sai khác nhau và metric khác nhau,
và vì kết quả định vị chỉ có ý nghĩa khi được chấm như bài toán segmentation, không phải như
tác dụng phụ của phân loại.

| task | đầu vào | đầu ra | metric chính |
|---|---|---|---|
| T1 — phân loại lỗi | toàn ảnh | xác suất lỗi → PASS/FAIL tại ngưỡng đã chọn | F1 và recall tại mức false-positive cố định |
| T2 — phân vùng lỗi | toàn ảnh | xác suất lỗi từng pixel → mask tại ngưỡng đã chọn | Dice / IoU, pixel ROC-AUC |

Một chi tiết bị đánh FAIL (T1) khi bằng chứng từ phân vùng hoặc điểm phân loại vượt ngưỡng vận
hành; mask (T2) giải thích lý do bị fail. Cả hai model phải đánh giá được một cách độc lập.

**Không thuộc mục tiêu (hiện tại):** phân loại *loại* lỗi (bộ dữ liệu chỉ có một lớp lỗi),
đo kích thước lỗi bằng milimét (chưa hiệu chuẩn), hành động điều khiển quá trình, kết hợp nhiều
camera, và mọi giao diện người dùng ngoài milestone dịch vụ suy luận sau này.

## 3. Kiến trúc kỹ thuật

```
archive thô ──► audit ──► manifest ──► splits ──► dataloader ──► model ──► đánh giá
   (cục bộ)     (M1)        (M1)        (M1)                        (M2/M3)
```

* **Tầng dữ liệu (milestone này).** Discovery dựa trên cấu trúc quan sát được trên đĩa, không
  dựa trên giả định: `train/<id>.png` + `train/<id>_GT.png`. Mọi ảnh đều có mask; chi tiết không
  lỗi mang mask toàn số 0, nên nhãn được suy từ nội dung mask. Không sửa gì âm thầm: anomaly
  được báo cáo và loại khỏi manifest.
* **Tầng model (M2/M3).** PyTorch. T1: CNN pretrained ImageNet (nhóm ResNet-18 / EfficientNet-B0)
  cho một logit. T2: U-Net với encoder pretrained cho một logit mỗi pixel. Mixed supervision
  (chỉ dùng nhãn ảnh) là mục tiêu mở rộng, không nằm trong kế hoạch.
* **Huấn luyện.** GPU trên Modal. Run điều khiển bằng config (`configs/`), seed cố định, log
  theo từng run, notebook không phải nguồn sự thật. Checkpoint và run không bao giờ commit.
* **Đánh giá.** Validation chọn ngưỡng và siêu tham số; test set chỉ được đánh giá một lần cho
  mỗi họ model, báo cáo val và test đặt cạnh nhau.
* **Phục vụ (M5).** Xuất model TorchScript/ONNX sau một dịch vụ FastAPI nhỏ với ngân sách độ trễ
  nêu rõ. Chưa bắt đầu, chưa thiết kế chi tiết.
* **MLOps.** Tái lập được mang bằng artifact, không bằng trí nhớ: file config, hash manifest,
  hash split, git commit, seed và metric trong một bản ghi kết quả cho mỗi run.

## 4. Phạm vi milestone

**M1 — thiết lập và audit dữ liệu (milestone này).**

Trong phạm vi: khung repository, đặc tả dự án và kế hoạch thực nghiệm, script kiểm tra/audit dữ
liệu, manifest đọc được bằng máy, validation split stratified tái lập được chỉ từ training set
chính thức, minh hoạ mẫu từ dữ liệu train, unit test tập trung trên fixture tổng hợp, và báo cáo
audit.

Ngoài phạm vi: mọi model, mọi vòng lặp huấn luyện, mọi API, frontend, dashboard, triển khai
Modal, container image, hay phân tích cần đến model đã huấn luyện.

Tiêu chí hoàn thành: mọi con số trong `reports/dataset-audit.md` được tái lập bằng một lệnh trên
bản checkout mới khi đã có archive, và unit test pass mà không cần dataset.

## 5. Metric đánh giá

**T1 — phân loại.** Tỉ lệ lỗi ~10,7%, nên accuracy vô nghĩa.

* PR-AUC và ROC-AUC (không phụ thuộc ngưỡng).
* F1 tại ngưỡng vận hành được chọn trên validation.
* Recall tại FPR ≤ 1% và ≤ 5% (các điểm vận hành chi phí cố định, so sánh được giữa các model).
* Confusion matrix tại ngưỡng vận hành đã chọn, có xem lại các ca false-negative.
* Bất định: bootstrap 95% CI trên test set, và trung bình ± độ lệch chuẩn qua ≥ 3 seed cho phương sai huấn luyện.

**T2 — phân vùng.**

* Dice và IoU tại ngưỡng pixel chọn trên validation.
* Pixel ROC-AUC, và per-image best Dice (chất lượng định vị không phụ thuộc hiệu chuẩn ngưỡng).
* Mức vùng: tỉ lệ ảnh lỗi có ít nhất một vùng dự đoán chồng lấn ground truth tại IoU ≥ 0,1 và
  ≥ 0,3 (lỗi *được tìm thấy* so với lỗi *được khoanh đúng*).
* Mọi metric được báo cáo với cùng tiền xử lý và chính sách resize dùng lúc suy luận.

## 6. Tiêu chí thành công

Tạm thời, sẽ được neo lại sau lần chạy baseline đầu tiên chứ không được chỉnh sau đó:

| tiêu chí | mục tiêu |
|---|---|
| T1 test F1 | ≥ 0,95 |
| T1 test recall tại FPR ≤ 5% | ≥ 0,95 |
| T2 test Dice | ≥ 0,60 |
| T2 định vị lỗi (IoU ≥ 0,1) | ≥ 0,90 số ảnh lỗi |
| Kỹ thuật | audit + split tái lập bằng một lệnh; không "liếc" test set; mọi số báo cáo do script sinh ra |

Nếu trượt mục tiêu, kết quả trung thực là một kết quả âm tính có ghi chép kèm phân tích lỗi,
không phải một mục tiêu bị sửa. Mục tiêu chỉ được phép sửa *trước khi* chạy baseline.

## 7. Rủi ro và hạn chế đã biết

* **Lớp dương nhỏ.** Tổng cộng 356 mẫu lỗi; ước lượng theo lớp có CI rộng, khác biệt metric nhỏ
  giữa các model có thể chỉ là nhiễu. Giảm nhẹ: lặp seed, bootstrap CI, điểm vận hành cố định.
* **Dữ liệu một miền.** Một họ chi tiết, một thiết lập chiếu sáng, ảnh đã cắt. Mọi tuyên bố về
  khả năng tổng quát hoá ngoài miền này đều không có cơ sở.
* **Độ chi tiết annotation.** Mỗi ảnh lỗi có một mask (tối đa 3 thành phần liên thông quan sát
  được). Không có nhãn loại lỗi, và không đảm bảo mọi bất thường bề mặt nhỏ đều được gán nhãn.
* **Nhạy cảm ngưỡng.** Cả hai task cần một điểm vận hành tường minh; kết quả không nêu ngưỡng
  thì không so sánh được.
* **Rủi ro tái lập.** CUDA kernel không tất định; ảnh resize nhưng interpolation không được ghi
  lại; dữ liệu trôi âm thầm. Giảm nhẹ: hash manifest, ghi lại tiền xử lý, seed cố định.
* **Giấy phép.** CC BY-NC-SA 4.0: chỉ phi thương mại; đây là project nghiên cứu/portfolio, không
  phải sản phẩm để bán.

## 8. Sản phẩm bàn giao theo milestone

| milestone | sản phẩm | bằng chứng thành công |
|---|---|---|
| M1 | báo cáo audit, manifest, splits, đặc tả, kế hoạch | tái lập bằng một lệnh, test pass |
| M2 | baseline phân loại và nghiên cứu ngưỡng | bảng kết quả val + test, có CI |
| M3 | baseline phân vùng lỗi | bảng Dice/IoU, gallery overlay |
| M4 | tối ưu (export, batching, latency) | độ trễ đo được và chênh lệch accuracy |
| M5 | dịch vụ suy luận | dịch vụ tái lập được + smoke test |
| M6 | báo cáo cuối | quyết định, kết quả âm tính, hồi tưởng |
