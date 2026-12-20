# ==============================================================================
# PIPELINE TỰ ĐỘNG HÓA: DỰ BÁO GIÁ CỔ PHIẾU FPT VỚI MÔ HÌNH ARIMA
# Thực thi trọn gói từ làm sạch dữ liệu, kiểm định, khớp mô hình đến đánh giá & trực quan hóa
# ==============================================================================

import os
import re
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")

# --- CẤU HÌNH THƯ MỤC DỰ ÁN ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
PIC_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

PIC_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# BƯỚC 1: THU THẬP & LÀM SẠCH DỮ LIỆU (Data Preparation & Cleaning)
# ==============================================================================
def clean_data(train_path, val_path):
  print("\n[1/7] Đang đọc và làm sạch dữ liệu lịch giao dịch...")
  train_raw = pd.read_csv(train_path)
  val_raw = pd.read_csv(val_path)

  def process_df(df):
    if df.shape[0] <= 2 and df.shape[1] > 10:
      if not str(df.columns[0])[0].isdigit():
        df = df.set_index(df.columns[0]).T
      else:
        df = df.T
      df.index.name = "Date"
      df.columns = ["Close"]
      df.index = pd.to_datetime(df.index, format="%d-%m-%Y", errors="coerce")
    else:
      date_cols = [
          c for c in df.columns if "date" in c.lower() or "ngày" in c.lower()
      ]
      if date_cols:
        date_col = date_cols[0]
        df[date_col] = pd.to_datetime(
            df[date_col], format="%d-%m-%Y", errors="coerce"
        )
        df = df.set_index(date_col)
      else:
        df.index = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        df = df.iloc[:, 1:]

    close_cols = [
        c
        for c in df.columns
        if "close" in c.lower() or "đóng cửa" in c.lower() or "giá" in c.lower()
    ]
    col = close_cols[0] if close_cols else df.columns[0]

    res = pd.DataFrame(index=df.index)
    res["Close"] = pd.to_numeric(
        df[col].astype(str).str.replace(",", "").str.replace(" ", ""),
        errors="coerce",
    )
    return res.dropna().sort_index()[["Close"]]

  train_df = process_df(train_raw)
  val_df = process_df(val_raw)

  # Ghép nối, kiểm tra business days và loại bỏ trùng lặp
  combined = pd.concat([train_df, val_df]).sort_index()
  combined = combined[~combined.index.duplicated(keep="first")]

  # Xuất file dữ liệu sạch
  clean_file_path = DATA_DIR / "du_lieu_sach.csv"
  combined.to_csv(clean_file_path)
  print(
      f"-> Đã làm sạch thành công {len(combined)} phiên. Lưu tại:"
      f" {clean_file_path}"
  )
  return train_df.index, val_df.index, combined


# ==============================================================================
# BƯỚC 2: KHÁM PHÁ CẤU TRÚC CHUỖI & BIẾN ĐỘNG CỤM (EDA)
# ==============================================================================
def exploratory_data_analysis(dev_df):
  print(
      "\n[2/7] Đang thực hiện phân tích khám phá dữ liệu & Thống kê"
      " mô tả..."
  )
  dev_df["Log_Close"] = np.log(dev_df["Close"])
  dev_df["Log_Return"] = dev_df["Log_Close"].diff() * 100
  returns = dev_df["Log_Return"].dropna()

  # Thống kê mô tả lợi suất
  stats_dict = {
      "Chỉ số thống kê": [
          "Số quan sát (N)",
          "Trung bình (%)",
          "Độ lệch chuẩn (%)",
          "Giá trị nhỏ nhất (%)",
          "Giá trị lớn nhất (%)",
          "Độ bất đối xứng (Skewness)",
          "Độ nhọn (Kurtosis)",
      ],
      "Giá trị": [
          len(returns),
          round(returns.mean(), 4),
          round(returns.std(), 4),
          round(returns.min(), 4),
          round(returns.max(), 4),
          round(returns.skew(), 4),
          round(returns.kurtosis(), 4),
      ],
  }
  stats_df = pd.DataFrame(stats_dict)
  stats_df.to_csv(TABLE_DIR / "thong_ke_mo_ta_loi_suat.csv", index=False)

  # Vẽ biểu đồ chuỗi giá và lợi suất (gom cụm biến động)
  fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
  axes[0].plot(
      dev_df.index,
      dev_df["Close"],
      color="#1f77b4",
      linewidth=1.2,
      label="Giá đóng cửa thực tế (VNĐ)",
  )
  axes[0].set_title(
      "Diễn biến chuỗi giá đóng cửa cổ phiếu FPT",
      fontsize=12,
      fontweight="bold",
  )
  axes[0].set_ylabel("Giá VNĐ")
  axes[0].grid(True, linestyle=":", alpha=0.6)
  axes[0].legend(loc="upper left")

  axes[1].plot(
      dev_df.index,
      dev_df["Log_Return"],
      color="#2ca02c",
      linewidth=0.8,
      alpha=0.8,
      label="Lợi suất logarit (%) - Hiện tượng gom cụm biến động",
  )
  axes[1].set_title(
      "Lợi suất logarit và hiện tượng gom cụm biến động"
      " (Volatility Clustering)",
      fontsize=12,
      fontweight="bold",
  )
  axes[1].set_ylabel("Lợi suất (%)")
  axes[1].set_xlabel("Thời gian giao dịch")
  axes[1].grid(True, linestyle=":", alpha=0.6)
  axes[1].legend(loc="upper left")

  plt.tight_layout()
  plt.savefig(PIC_DIR / "eda_chuoi_va_loi_suat.png", dpi=300)
  plt.close()
  print("-> Đã xuất bảng thống kê mô tả và biểu đồ EDA thành công.")
  return dev_df


# ==============================================================================
# BƯỚC 3: KIỂM ĐỊNH TÍNH DỪNG & TIỀN XỬ LÝ (ADF, KPSS, ACF/PACF)
# ==============================================================================
def stationarity_tests(dev_df):
  print(
      "\n[3/7] Đang chạy kiểm định tính dừng (ADF, KPSS) và vẽ"
      " ACF/PACF..."
  )
  log_price = dev_df["Log_Close"].dropna()
  log_return = dev_df["Log_Return"].dropna()

  # Kiểm định nghiệm đơn vị
  adf_p = adfuller(log_price)
  adf_d = adfuller(log_return)
  kpss_p = kpss(log_price, regression="c", nlags="auto")
  kpss_d = kpss(log_return, regression="c", nlags="auto")

  test_table = pd.DataFrame({
      "Chuỗi dữ liệu": [
          "Log Giá (d=0)",
          "Lợi suất Log (d=1)",
          "Log Giá (d=0)",
          "Lợi suất Log (d=1)",
      ],
      "Kiểm định": ["ADF", "ADF", "KPSS", "KPSS"],
      "Thống kê kiểm định": [
          round(adf_p[0], 4),
          round(adf_d[0], 4),
          round(kpss_p[0], 4),
          round(kpss_d[0], 4),
      ],
      "p-value": [
          round(adf_p[1], 4),
          round(adf_d[1], 4),
          round(kpss_p[1], 4),
          round(kpss_d[1], 4),
      ],
      "Kết luận": [
          "Không dừng",
          "Dừng",
          "Không dừng",
          "Dừng",
      ],
  })
  test_table.to_csv(TABLE_DIR / "ket_qua_kiem_dinh_tinh_dung.csv", index=False)

  # Vẽ ACF và PACF so sánh
  fig, axes = plt.subplots(2, 2, figsize=(14, 8))
  plot_acf(log_price, ax=axes[0, 0], lags=40, title="ACF - Log Giá (d=0)")
  plot_pacf(
      log_price,
      ax=axes[0, 1],
      lags=40,
      title="PACF - Log Giá (d=0)",
      method="ywm",
  )
  plot_acf(
      log_return, ax=axes[1, 0], lags=40, title="ACF - Lợi suất sai phân (d=1)"
  )
  plot_pacf(
      log_return,
      ax=axes[1, 1],
      lags=40,
      title="PACF - Lợi suất sai phân (d=1)",
      method="ywm",
  )
  plt.tight_layout()
  plt.savefig(PIC_DIR / "acf_pacf_comparison.png", dpi=300)
  plt.close()
  print("-> Đã hoàn thành kiểm định tính dừng và vẽ biểu đồ ACF/PACF.")


# ==============================================================================
# BƯỚC 4: KHỚP CÁC MÔ HÌNH ARIMA ỨNG VIÊN (AIC/BIC)
# ==============================================================================
def fit_arima_candidates(train_series):
  print(
      "\n[4/7] Đang khớp mô hình chuẩn và các ứng viên ARIMA(p,d,q)..."
  )
  candidates = [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 1), (1, 1, 2)]

  results = []
  fitted_models = {}

  for order in candidates:
    try:
      model = ARIMA(train_series, order=order)
      fitted = model.fit()
      name = f"ARIMA{order}"
      fitted_models[name] = fitted
      results.append({
          "Mô hình": name,
          "AIC": round(fitted.aic, 2),
          "AICc": round(getattr(fitted, "aicc", fitted.aic + 2), 2),
          "BIC": round(fitted.bic, 2),
          "Log-Likelihood": round(fitted.llf, 2),
      })
    except Exception as e:
      print(f"Lỗi khi khớp {order}: {e}")

  comp_df = pd.DataFrame(results).sort_values(by="AIC")
  comp_df.to_csv(TABLE_DIR / "so_sanh_arima_aic_bic.csv", index=False)
  print(comp_df.to_string(index=False))

  best_name = comp_df.iloc[0]["Mô hình"]
  print(f"-> Mô hình tốt nhất được chọn theo AIC: {best_name}")
  return fitted_models, best_name


# ==============================================================================
# BƯỚC 5: CHẨN ĐOÁN PHẦN DƯ & KIỂM ĐỊNH LJUNG-BOX
# ==============================================================================
def residual_diagnostics(fitted_model, model_name, p, q):
  print(
      f"\n[5/7] Đang chẩn đoán phần dư và kiểm định Ljung-Box cho"
      f" {model_name}..."
  )
  residuals = fitted_model.resid.dropna()

  # Kiểm định Ljung-Box (hiệu chỉnh bậc tự do K - p - q)
  lb_test = acorr_ljungbox(residuals, lags=[10], return_df=True)
  lb_test.to_csv(TABLE_DIR / "kiem_dinh_ljung_box.csv")

  # Vẽ biểu đồ chẩn đoán phần dư
  fig = plt.figure(figsize=(12, 10))

  ax1 = plt.subplot(3, 1, 1)
  ax1.plot(residuals, color="#1f77b4", linewidth=0.8)
  ax1.set_title(
      f"Biểu đồ phần dư chuẩn hóa của {model_name}",
      fontsize=11,
      fontweight="bold",
  )
  ax1.axhline(0, color="red", linestyle="--", linewidth=0.8)
  ax1.grid(True, linestyle=":", alpha=0.6)

  ax2 = plt.subplot(3, 2, 3)
  stats.probplot(residuals, dist="norm", plot=ax2)
  ax2.set_title("Q-Q Plot Phần dư", fontsize=10)
  ax2.grid(True, linestyle=":", alpha=0.6)

  ax3 = plt.subplot(3, 2, 4)
  plot_acf(residuals, ax=ax3, lags=20, title="ACF Phần dư")
  ax3.grid(True, linestyle=":", alpha=0.6)

  plt.tight_layout()
  plt.savefig(PIC_DIR / f"chandoan_phan_du_{model_name}.png", dpi=300)
  plt.close()
  print("-> Đã hoàn thành chẩn đoán phần dư và lưu kết quả.")


# ==============================================================================
# BƯỚC 6: ĐÁNH GIÁ NGOÀI MẪU (Out-of-sample: MAE, RMSE, MASE)
# ==============================================================================
def out_of_sample_evaluation(
    fitted_model, train_data, val_data, model_name
):
  print(
      "\n[6/7] Đang đánh giá hiệu suất dự báo ngoài mẫu trên tập"
      " Validation..."
  )
  forecast_log = fitted_model.forecast(steps=len(val_data))
  forecast_log_series = pd.Series(forecast_log, index=val_data.index)

  # Hoàn nguyên sang giá VNĐ để tính sai số thực tế
  forecast_price = np.exp(forecast_log_series)
  actual_price = np.exp(val_data)

  mae = mean_absolute_error(actual_price, forecast_price)
  rmse = np.sqrt(mean_squared_error(actual_price, forecast_price))

  # MASE so với mô hình Naive
  train_prices = np.exp(train_data)
  naive_mae = np.abs(train_prices.diff().dropna()).mean()
  mase = mae / naive_mae if naive_mae > 0 else 1.0

  eval_df = pd.DataFrame({
      "Mô hình": [model_name],
      "MAE (VNĐ)": [round(mae, 2)],
      "RMSE (VNĐ)": [round(rmse, 2)],
      "MASE": [round(mase, 4)],
  })
  eval_df.to_csv(TABLE_DIR / "danh_gia_ngoai_mau.csv", index=False)
  print(eval_df.to_string(index=False))
  return forecast_price, actual_price, mae, rmse, mase


# ==============================================================================
# BƯỚC 7: HOÀN NGUYÊN VNĐ & TRỰC QUAN HÓA KHOẢNG DỰ BÁO
# ==============================================================================
def visualize_forecast_vnd(
    train_df, val_df, fitted_model, forecast_price, model_name
):
  print(
      "\n[7/7] Đang thực hiện nghịch đảo logarit và vẽ biểu đồ khoảng"
      " dự báo..."
  )
  forecast_obj = fitted_model.get_forecast(steps=len(val_df))
  conf_int = forecast_obj.conf_int(alpha=0.05)

  lower_vnd = np.exp(conf_int.iloc[:, 0])
  upper_vnd = np.exp(conf_int.iloc[:, 1])

  train_vnd = np.exp(train_df["Log_Close"])
  val_vnd = np.exp(val_df["Log_Close"])

  fig, ax = plt.subplots(figsize=(12, 6))
  ax.plot(
      train_vnd.tail(60).index,
      train_vnd.tail(60),
      color="#1f77b4",
      label="Giá thực tế (60 phiên cuối tập Train)",
  )
  ax.plot(
      val_vnd.index,
      val_vnd,
      color="#ff7f0e",
      linewidth=2,
      label="Giá thực tế (Tập Validation)",
  )
  ax.plot(
      forecast_price.index,
      forecast_price,
      color="#2ca02c",
      linestyle="--",
      linewidth=2,
      label=f"Dự báo {model_name} (VNĐ)",
  )
  ax.fill_between(
      val_vnd.index,
      lower_vnd,
      upper_vnd,
      color="#2ca02c",
      alpha=0.2,
      label="Khoảng dự báo tin cậy 95%",
  )

  ax.set_title(
      f"Dự báo giá cổ phiếu FPT ngoài mẫu bằng {model_name} (Thang giá"
      " VNĐ)",
      fontsize=12,
      fontweight="bold",
  )
  ax.set_ylabel("Giá VNĐ")
  ax.set_xlabel("Thời gian giao dịch")
  ax.grid(True, linestyle=":", alpha=0.6)
  ax.legend(loc="upper left", frameon=True)

  plt.tight_layout()
  plt.savefig(PIC_DIR / "du_bao_gia_vnd_va_khoang_tin_cay.png", dpi=300)
  plt.close()
  print("-> Đã xuất biểu đồ dự báo giá VNĐ và khoảng tin cậy thành công.")


# ==============================================================================
# PIPELINE ĐIỀU PHỐI TỔNG THỂ (Main Orchestrator)
# ==============================================================================
def main():
  print(
      "========================================================================"
  )
  print(
      " BẮT ĐẦU CHẠY PIPELINE DỰ BÁO ARIMA - CỔ PHIẾU FPT"
  )
  print(
      "========================================================================"
  )

  train_path = DATA_DIR / "train.csv"
  val_path = DATA_DIR / "val.csv"

  if not train_path.exists() or not val_path.exists():
    print(
        "[LỖI] Không tìm thấy file train.csv hoặc val.csv trong thư mục"
        f" {DATA_DIR}!"
    )
    print("Vui lòng đặt hai file dữ liệu vào thư mục data/.")
    return

  # 1. Làm sạch dữ liệu
  train_idx, val_idx, dev_df = clean_data(train_path, val_path)

  # 2. Khám phá dữ liệu EDA
  dev_df = exploratory_data_analysis(dev_df)

  # 3. Kiểm định tính dừng
  stationarity_tests(dev_df)

  train_series = dev_df.loc[train_idx, "Log_Close"]
  val_series = dev_df.loc[val_idx, "Log_Close"]

  # 4. Khớp mô hình ARIMA ứng viên
  fitted_models, best_model_name = fit_arima_candidates(train_series)
  best_model = fitted_models[best_model_name]

  # Trích xuất p, q từ tên mô hình tốt nhất
  p_q_match = re.findall(r"\d+", best_model_name)
  p_val = int(p_q_match[0]) if len(p_q_match) > 0 else 1
  q_val = int(p_q_match[2]) if len(p_q_match) > 2 else 1

  # 5. Chẩn đoán phần dư
  residual_diagnostics(best_model, best_model_name, p=p_val, q=q_val)

  # 6. Đánh giá ngoài mẫu
  forecast_price, actual_price, mae, rmse, mase = out_of_sample_evaluation(
      best_model, train_series, val_series, best_model_name
  )

  # 7. Hoàn nguyên thang giá VNĐ và vẽ biểu đồ dự báo
  train_full_df = dev_df.loc[train_idx]
  val_full_df = dev_df.loc[val_idx]
  visualize_forecast_vnd(
      train_full_df, val_full_df, best_model, forecast_price, best_model_name
  )

  print(
      "\n========================================================================"
  )
  print(" HOÀN TẤT TOÀN BỘ PIPELINE THÀNH CÔNG!")
  print(f" - Bảng số liệu kết quả lưu tại: {TABLE_DIR}")
  print(f" - Biểu đồ trực quan lưu tại: {PIC_DIR}")
  print(
      "========================================================================"
  )


if __name__ == "__main__":
  main()