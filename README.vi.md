# Phân tích và Dự báo Giá Đóng cửa Cổ phiếu FPT bằng Mô hình ARIMA

[English](README.md) | **Tiếng Việt**

Pipeline Python tự động hóa phân tích chuỗi thời gian và dự báo giá đóng cửa cổ phiếu **FPT (HOSE: FPT)** giai đoạn `2024–2026` bằng họ mô hình **ARIMA**, bao gồm kiểm định tính dừng, lựa chọn mô hình theo AIC/BIC, chẩn đoán phần dư, đánh giá ngoài mẫu theo thang giá VNĐ và xuất biểu đồ trực quan.

---

## Tổng quan quy trình

1. **Làm sạch dữ liệu:** Đọc `train.csv` và `val.csv`, chuẩn hóa ngày giao dịch, làm sạch định dạng số, sắp xếp theo thời gian, khử trùng lặp và lưu `du_lieu_sach.csv`.
2. **Phân tích khám phá (EDA):** Tính giá logarit (`log(Close)`) và lợi suất logarit (%), xuất bảng thống kê mô tả (`thong_ke_mo_ta_loi_suat.csv`), vẽ biểu đồ chuỗi giá và hiện tượng gom cụm biến động.
3. **Kiểm định tính dừng & ACF/PACF:** Thực hiện kiểm định **ADF** và **KPSS** trên chuỗi log giá (`d = 0`) và lợi suất log (`d = 1`), xuất biểu đồ ACF/PACF so sánh.
4. **Khớp & so sánh mô hình ARIMA:** Huấn luyện 6 ứng viên — `(0,1,0)`, `(1,1,0)`, `(0,1,1)`, `(1,1,1)`, `(2,1,1)`, `(1,1,2)` — trên tập huấn luyện và xếp hạng theo **AIC**, **AICc**, **BIC** và Log-Likelihood.
5. **Chẩn đoán phần dư:** Chạy kiểm định tự tương quan **Ljung-Box** (`lag = 10`) và xuất biểu đồ phần dư chuẩn hóa, Q-Q Plot, ACF phần dư.
6. **Đánh giá ngoài mẫu:** Dự báo trên tập thẩm định, nghịch đảo logarit về thang giá VNĐ và tính **MAE**, **RMSE**, **MASE** (so với mô hình Naive).
7. **Trực quan hóa dự báo:** Vẽ 60 phiên cuối tập huấn luyện, giá thực tế tập thẩm định, đường dự báo điểm và **khoảng dự báo tin cậy 95%**.

---

## Phân chia dữ liệu

| Tập dữ liệu | Đường dẫn | Khoảng thời gian | Số phiên |
| :--- | :--- | :---: | :---: |
| **Train** | `02_Du_lieu_goc/train.csv` | `2024-01-02` → `2025-12-10` | 507 |
| **Validation** | `02_Du_lieu_goc/val.csv` | `2025-12-11` → `2026-05-12` | 109 |
| **Test (giữ riêng)** | `02_Du_lieu_goc/test.csv` | `2026-05-13` → `2026-10-13` | 109 |

*(Tệp `du_lieu_sach.csv` gộp Train + Validation gồm `616` quan sát đã làm sạch.)*

---

## Kết quả chính

### Thống kê mô tả lợi suất logarit (`N = 615`)
- **Trung bình:** `-0.0043%` | **Độ lệch chuẩn:** `1.8245%`
- **Nhỏ nhất / Lớn nhất:** `-7.2475%` / `6.7151%`
- **Skewness:** `0.0954` | **Kurtosis:** `2.7836`

### Kiểm định tính dừng
| Chuỗi dữ liệu | Kiểm định | Thống kê | p-value | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| Log Giá (`d = 0`) | ADF | -1.1486 | 0.6953 | Không dừng |
| Lợi suất Log (`d = 1`) | ADF | -18.7978 | 0.0000 | Dừng |
| Log Giá (`d = 0`) | KPSS | 0.7641 | 0.0100 | Không dừng |
| Lợi suất Log (`d = 1`) | KPSS | 0.7771 | 0.0100 | Dừng |

### So sánh các mô hình ARIMA (xếp theo AIC)
| Mô hình | AIC | AICc | BIC | Log-Likelihood |
| :--- | :---: | :---: | :---: | :---: |
| **`ARIMA(0, 1, 0)`** | **-2654.65** | **-2654.64** | **-2650.43** | 1328.33 |
| `ARIMA(0, 1, 1)` | -2654.09 | -2654.07 | -2645.64 | 1329.05 |
| `ARIMA(1, 1, 2)` | -2654.01 | -2653.93 | -2637.10 | 1331.01 |
| `ARIMA(2, 1, 1)` | -2653.92 | -2653.84 | -2637.02 | 1330.96 |
| `ARIMA(1, 1, 0)` | -2653.85 | -2653.82 | -2645.39 | 1328.92 |
| `ARIMA(1, 1, 1)` | -2653.30 | -2653.25 | -2640.62 | 1329.65 |

### Chẩn đoán & Sai số ngoài mẫu (`ARIMA(0, 1, 0)`)
- **Ljung-Box (`lag = 10`):** `stat = 0.0027`, `p-value = 1.0`
- **Sai số trên tập Validation:** `MAE = 9,944.12 VNĐ`, `RMSE = 12,668.26 VNĐ`, `MASE = 8.8852`

*(Lưu ý: Mô hình bước ngẫu nhiên `ARIMA(0, 1, 0)` tạo ra đường dự báo điểm phẳng trên miền logarit, phản ánh giới hạn của ARIMA tuyến tính đơn biến khi dự báo dài hạn trên cổ phiếu có xu hướng biến động mạnh.)*

---

## Cấu trúc thư mục

```text
.
├── 02_Du_lieu_goc/
│   ├── train.csv                              # Tập huấn luyện gốc (507 phiên)
│   ├── val.csv                                # Tập thẩm định gốc (109 phiên)
│   └── test.csv                               # Tập kiểm tra giữ riêng (109 phiên)
├── 03_MaLenhSauKhiGopvaDuLieuSach/
│   ├── main.py                                # Pipeline ARIMA tự động hoàn chỉnh
│   ├── train.csv                              # Bản sao làm việc của tập train
│   ├── val.csv                                # Bản sao làm việc của tập val
│   ├── du_lieu_sach.csv                       # Dữ liệu sạch đã gộp (616 phiên)
│   └── output/
│       ├── pic/                               # Biểu đồ chẩn đoán & dự báo (PNG)
│       └── tables/                            # Bảng thống kê, kiểm định & sai số (CSV)
├── README.md                                  # Tài liệu tiếng Anh
└── README.vi.md                               # Tài liệu tiếng Việt
```

---

## Cài đặt & Khởi chạy

Yêu cầu Python >= 3.8.

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels scipy
cd 03_MaLenhSauKhiGopvaDuLieuSach
python main.py
```

Toàn bộ bảng kết quả CSV sẽ được xuất vào `output/tables/` và biểu đồ PNG vào `output/pic/`.
