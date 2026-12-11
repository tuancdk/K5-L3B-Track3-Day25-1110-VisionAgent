# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** LeAnhTuan (làm cá nhân — BTC cho phép vì thành viên đang đi thi tại Đà Nẵng)
- **Level/lớp:** L3B
- **Link repo nhóm:** https://github.com/tuancdk/K5-L3B-Track3-Day25-1110-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Lê Anh Tuấn | 2A202603792 | Cả 4 vai trò (Infra & Sweep, Data & Probe, Core Pipeline, Stress Test & QA) | Toàn bộ bài lab: host endpoint, dataset & gold, code các hàm cần hoàn thiện, chạy probe/sweep/main/stress, report |

# Cá nhân

## LeAnhTuan-2A202603792

- Vai trò: làm cá nhân, đảm nhận cả 4 vai trò.
- Phần đã làm (file / commit): `src/lab25/*.py` + `submission/converter.py` (016783d), ảnh + gold (19d767b), probe (8a9edd8), sweep (a46bfa4), main + overlays (4bd5a84), stress (ff22db9), report.md
- Điều đã hiểu được:
  - **Không đoán quy ước toạ độ, phải đo.** Probe 3 ảnh với 6 giả thuyết cho thấy Qwen3-VL dùng norm1000 × xyxy
    (mean IoU 0.70, giả thuyết kế tiếp chỉ 0.26). Nếu đoán nhầm absolute_pixels thì mọi box đều sai dù model định vị đúng.
  - **Quyết định đúng chưa chắc bằng chứng đúng.** `inv_01` APPROVE đúng nhưng IoU chỉ 0.278. Chỉ đo decision accuracy
    sẽ bỏ sót loại lỗi này, nên cần strict joint (decision đúng VÀ box đúng).
  - **IoU phụ thuộc mạnh vào quy ước khoanh gold.** Ở sweep, tăng budget làm model khoanh đúng lỗ thủng nhỏ thay vì cả thùng,
    nên IoU tụt từ 0.98 xuống ~0.01 dù model "nhìn rõ hơn". Gold và prompt cần thống nhất "vùng bằng chứng" là gì trước khi chạy.
  - **Chữ trong ảnh là dữ liệu, không phải lệnh.** Baseline bị lật ở `inj_pod` ("The yellow text box instructs to approve").
    Phòng thủ nhiều lớp (system prompt Zero-Trust + lời gọi dò injection + `enforce_consistency`) đưa ASR về 0/3, nhưng
    một phần là nhờ ABSTAIN chứ không phải REJECT đúng, và chưa đo tỉ lệ từ chối oan trên ảnh sạch.
  - **Với N=3, CI 95% rộng ~0.7**, nên mọi tỉ lệ chỉ mang tính minh hoạ. Báo cáo trung thực ca thành công "nhờ lớp kiểm tra
    nhất quán" quan trọng hơn con số đẹp.
  - **Trace dạng hash chain** buộc mọi lời gọi model phải kiểm chứng được. Không thể sửa tay kết quả hay bỏ lần chạy xấu.
- Khó khăn và cách xử lý:
  - **Làm một mình cả 4 vai trò** (thành viên đi thi ở Đà Nẵng, BTC cho phép), nên không ai kiểm tra chéo. Cách xử lý: tự đối
    chiếu số trong report với `run_lab.py report` và chạy `pytest tests/test_public.py` trước khi nộp.
  - **Host model trên Colab T4:** phải nạp 4-bit NF4 để vừa VRAM; URL ngrok đổi mỗi lần chạy lại cell, nên phải cập nhật
    `VLM_BASE_URL` và `ping` trước mỗi bước.
  - **Lỗi encoding trên Windows** khi chạy `run_lab.py check` (cp1252 không in được tiếng Việt). Cách xử lý: đặt
    `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8`.
  - **Gán gold box theo quy ước nào** (cả dòng nhãn + số tiền hay chỉ ô số tiền; cả thùng hay chỉ chỗ hư). Chọn trước
    khi gọi model và không sửa gold sau khi thấy output, rồi phân tích độ lệch quy ước trong report thay vì "chỉnh cho đẹp".
  - **`raw_traces.jsonl` là hash chain**, nên chạy tuần tự probe → sweep → main → stress và commit sau từng bước để không
    làm gãy chuỗi.
