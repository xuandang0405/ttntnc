# Kết quả thực nghiệm mẫu — Lab 05

## Connect 4 (bàn 4×4, luật connect-3 trong baseline)
- Random vs Random, 1.000 ván: X thắng 601, O thắng 399, hòa 0 (seed 7). X có lợi thế đi trước trong mẫu này.
- Alpha-Beta cutoff 5 xét 496 nút trên bàn 4×4 connect-3.
- Move ordering theo cột gần trung tâm giảm số nút từ 4.729 xuống 2.481 ở cutoff 6.
- Với bàn 4 hàng, tăng số cột 4→7 làm số nút ở cutoff 5 tăng 496→3.017.
- Heuristic Alpha-Beta trên bàn chuẩn: cutoff 2, 4, 6 lần lượt xét 56, 648, 7.916 nút.

## Mean Connect 4
- Random vs Random, 100 ván bàn 4×4, luật connect-3: X thắng 80, O thắng 16, hòa 4 trong lần chạy mẫu.
- Ở trạng thái rỗng có 7 nước drop; khi có quân đối phương ở hàng đáy, các hành động mean được thêm theo cặp cột nguồn/đích.
- Alpha-Beta cutoff 1, 2, 3 xét lần lượt 4, 36, 118 nút trên bàn 4×4 rỗng.
- Vì thao tác mean có thể đảo chuyển cấu hình bàn cờ, cần phát hiện lặp trạng thái hoặc giới hạn số ply khi mô phỏng.

## Dots and Boxes
- Lưới 4×4 điểm có 24 cạnh, 9 ô. Số cấu hình cạnh tối đa là 2^24 = 16.777.216; số thứ tự vẽ cạnh bị chặn trên bởi 24!.
- Random vs Random, 100 ván trên lưới 3×3 điểm: X thắng 42, O thắng 41, hòa 17.
- Alpha-Beta cutoff 1–4 xét lần lượt 12, 144, 384, 1.740 nút trên lưới 3×3 điểm rỗng.
- Hoàn thành ô cho phép giữ lượt, vì vậy không thể giả định luân phiên người chơi sau mọi cạnh.

## Nhận xét tổng hợp
1. Alpha-Beta không thay đổi giá trị minimax tối ưu; move ordering tốt giúp tăng hiệu quả cắt tỉa.
2. Heuristic và cutoff cần thiết khi cây đầy đủ quá lớn; tăng cutoff làm chi phí tăng nhanh.
3. PMCS không cần heuristic thủ công nhưng độ ổn định phụ thuộc số playout và rollout policy.
4. Mean Connect 4 có branching factor lớn hơn Connect 4 do các hành động di chuyển quân đáy và có nguy cơ chu trình.
5. Dots and Boxes tăng độ phức tạp theo số cạnh còn lại; cơ chế thưởng ô làm thay đổi lượt đi.

**Lưu ý:** Đây là output mẫu được tạo trong môi trường thực thi hiện tại. Thời gian và kết quả Monte Carlo thay đổi theo máy, thư viện và seed. Các notebook Tic-Tac-Toe tham chiếu được giữ nguyên; hãy chạy lại và bổ sung bảng tổng hợp theo yêu cầu giảng viên nếu cần.
