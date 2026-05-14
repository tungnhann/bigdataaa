# Hybrid GNN-PatchTST Framework cho Dữ liệu Spatiotemporal

Đây là dự án tiêu chuẩn (vibe code) triển khai kiến trúc học sâu tiên tiến kết hợp **Graph Neural Networks (GNN)** và **Patch Time Series Transformer (PatchTST)**.

Mô hình này đặc biệt hiệu quả cho các bài toán dự báo chuỗi thời gian không gian (Spatiotemporal Time Series Forecasting) hoặc phát hiện bất thường (Anomaly Detection) trong các hệ thống có nhiều cảm biến/thực thể có tương tác lẫn nhau (ví dụ: giao thông, mạng máy tính, điện lưới).

---

## 🌟 Ý tưởng Thuật toán (Algorithm Requirements)

Để ứng dụng thành công đề tài của bạn vào bộ khung này, bạn cần hiểu rõ luồng đi của dữ liệu và những yêu cầu bắt buộc đối với dữ liệu đầu vào.

### 1. Yêu cầu về Dữ liệu Đầu vào

Mô hình Hybrid này cần **2 loại thông tin** cùng lúc:

*   **Đặc trưng Không gian (Spatial - GNN):** Mối liên hệ giữa các \"Node\" (nút).
    *   **Node:** Có thể là trạm cảm biến, IP mạng, cửa hàng, v.v.
    *   **Edge:** Mối liên hệ giữa chúng. Bạn cần cung cấp một **Adjacency Matrix (Ma trận kề)** hoặc một tập hợp **Edge Index**. Mối liên hệ có thể là khoảng cách vật lý, độ tương đồng, hoặc liên kết vật lý.
*   **Đặc trưng Thời gian (Temporal - PatchTST):** Chuỗi giá trị theo thời gian của từng Node.
    *   Ví dụ: Dữ liệu nhiệt độ đo được mỗi giờ trong 1 tháng tại 50 trạm khác nhau.

### 2. Data Flow (Luồng dữ liệu trong mô hình)

Khi dữ liệu đi qua mô hình (`src/models/hybrid.py`), các bước sau sẽ diễn ra:

1.  **Input Shape:** `[Batch_size, Seq_len, Num_nodes, Num_features]`
    *   Ví dụ: Nhìn lại `96` giờ qua (`Seq_len`), tại `50` trạm (`Num_nodes`), mỗi trạm có `1` đặc trưng là nhiệt độ (`Num_features`).
2.  **Spatial Processing (GNN):** 
    *   Tại *mỗi bước thời gian* trong `Seq_len`, dữ liệu của 50 trạm sẽ được đưa qua GNN (như GraphSAGE) cùng với cấu trúc đồ thị.
    *   GNN sẽ giúp các trạm \"trao đổi thông tin\" cho nhau. Trạm A sẽ học được thông tin từ trạm B kế bên nó.
    *   Output: `[Batch_size, Seq_len, Num_nodes, Hidden_dim]`
3.  **Temporal Processing (PatchTST):**
    *   Dữ liệu được xoay lại (reshape) để tập trung vào chuỗi thời gian của từng Node.
    *   Chuỗi thời gian `Seq_len` sẽ được cắt thành các mảnh nhỏ (Patches) độ dài `Patch_len` (Ví dụ cắt chuỗi 96 thành các mảnh 16).
    *   Các Patches này đưa qua Transformer Encoder để học xu hướng dài hạn và ngắn hạn.
4.  **Prediction:**
    *   Output cuối cùng thường có dạng `[Batch_size, Num_nodes, Pred_len]` (Dự đoán `Pred_len` bước tiếp theo cho tất cả các nodes).

---

## 🛠️ Hướng dẫn Áp dụng Đề tài của Bạn (How to Apply)

Để đưa dataset của riêng bạn vào khung này, hãy thực hiện theo các bước sau:

### Bước 1: Chuẩn bị Dữ liệu (ETL)

Bạn có một file CSV chứa dữ liệu (ví dụ: `data.csv`).
1.  Hãy đặt file dữ liệu thô vào thư mục `data/raw/`.
2.  Chỉnh sửa (hoặc tạo mới) một file tiền xử lý để chuyển CSV thành Numpy Array dạng `[Total_Time_Steps, Num_nodes, Num_features]`.

### Bước 2: Xây dựng Đồ thị (Graph Construction)

Mở file `src/data_loader/graph_builder.py`. Bạn có 2 lựa chọn:
*   **Cách A (Có sẵn ma trận kề):** Nếu bạn có file `adj.csv` biểu diễn khoảng cách/kết nối giữa các node, hãy viết một hàm load file đó thành `edge_index` (tensor kích thước `[2, num_edges]`).
*   **Cách B (KNN Graph):** Nếu bạn không có kết nối rõ ràng, hãy sử dụng hàm `build_knn_graph` có sẵn. Nó sẽ tự động tính toán khoảng cách Euclidean giữa các node để tạo ra đồ thị.

### Bước 3: Cập nhật Cấu hình

Mở file `configs/default.yaml` và thay đổi các tham số sau cho khớp với dữ liệu của bạn:

```yaml
graph:
  num_nodes: 50         # Đổi thành số lượng Nút thực tế của bạn
  in_features: 1        # Đổi thành số đặc trưng mỗi Nút tại 1 thời điểm

data:
  seq_len: 96           # Bạn muốn nhìn lại bao xa trong quá khứ?
  pred_len: 24          # Bạn muốn dự báo bao xa trong tương lai?
```

### Bước 4: Chạy Mô hình

Khi mọi thứ đã sẵn sàng, bạn sẽ khởi tạo `Dataset`, load `DataLoader`, và truyền vào vòng lặp huấn luyện.
*File `main.py` sẽ được dùng để ráp nối các thành phần này lại (hiện đang được thiết lập ở các bước tiếp theo).*

---

## 📦 Cài đặt Môi trường

```bash
# Tạo môi trường ảo (khuyến nghị)
python -m venv venv
source venv/bin/activate  # Hoặc venv\\Scripts\\activate trên Windows

# Cài đặt thư viện
pip install -r requirements.txt
```

*Lưu ý: Bạn có thể cần cài đặt PyTorch và PyTorch Geometric theo phiên bản CUDA cụ thể của máy bạn. Tham khảo trang chủ PyTorch để lấy lệnh cài đặt phù hợp nhất.*
