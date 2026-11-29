# Phase 2 · Xác minh Face + Liveness + Voice

Bản cá nhân tách từ `release/submission` tại `31cd407c02ee00312f36894d2dda702872e19ed3`. Đây là HEAD được GitHub trả về khi chọn baseline. Branch có các checkpoint Face metric, AENet-Full, Emotion và YuNet cùng hướng dẫn chạy và cập nhật đăng ký theo tư thế. Việc nhóm phê duyệt chính thức commit này vẫn chưa được xác nhận. [Commit baseline](https://github.com/Quynh-Trang12/facial-attendance/commit/31cd407c02ee00312f36894d2dda702872e19ed3)

## Chọn baseline

Checkout chính của nhóm là `798f2e7`, nhánh webcam stub. Hai worktree local là `e71fcc0` với webcam, nhận diện và đăng ký hướng dẫn, và `49a1cd7` với bản GUI trước đó cùng các chỉnh sửa local chưa commit. GitHub trả về `8556c1d` cho nhánh tích hợp Emotion và `3474df8` cho main. Bản tracking local `22a9217` cũ hơn HEAD release đã chọn và chưa bao gồm một số bước hợp nhất và cập nhật đăng ký. Bản sao cá nhân được clone theo release và giữ nguyên lịch sử, checkpoint và cấu hình baseline. Không tìm thấy `PROJECT_CONTEXT.md` trong các bản đã kiểm tra. Phần kiểm chứng đọc README, `docs/setup.md`, `docs/attendance-demo.md`, mã Tk, cổng xác minh và các bộ regression.

## Chạy trên Apple Silicon

Từ thư mục bản cá nhân, dùng CPython ARM64 3.13 và Tk. Hai môi trường `.venv-face` và `.venv-voice` tách riêng. Face theo `requirements.txt` của baseline. Voice cài offline toàn bộ wheel đã xác minh trong bundle, bao gồm bốn backport dành cho CPython 3.13.

```sh
./scripts/setup_phase2.sh
./scripts/run_phase2.sh --camera 0
```

Nếu đã có cả hai môi trường tại bản cá nhân, chạy trực tiếp lệnh thứ hai. Thêm `--voice-device INDEX` khi phải chọn thiết bị khác. Dùng `./scripts/run_phase2.sh --demo-camera` để mở giao diện và kiểm tra quá trình khởi động worker bằng hình tổng hợp, không mở webcam. Ở chế độ này không có người thật để đăng ký hoặc xác minh.

Để mở chế độ xem trước của nhóm từ bản cá nhân, dùng cùng môi trường Face:

```sh
PYTHONPATH=src .venv-face/bin/python -B -m facial_attendance.ui.webcam_app \
  --local-workspace --detector yunet --camera 0 \
  --face-checkpoint artifacts/models/recognition/face-recognition-resnet18.pt \
  --emotion-checkpoint artifacts/models/emotion/best.pt
```

Lệnh thử nghiệm từ chối các cờ ghi điểm danh và đường dẫn cơ sở dữ liệu thay thế. Nó dùng `artifacts/experimental-multimodal/face.sqlite3` cho mặt và `artifacts/experimental-multimodal/voice.sqlite3` cho đặc trưng giọng nói. Kết quả xác minh kết hợp chỉ hiển thị trong phiên.

## Cách hoạt động

Ứng dụng Tk giữ pipeline webcam và cổng nhận diện hiện có. Cổng điểm danh của baseline kiểm tra liveness liên tục và nhận diện trên cùng ảnh phân tích. Chế độ thử nghiệm lấy ID người, phiên và lần xác minh từ cổng này. Giao diện chờ một xác minh mặt hiện hành trước khi gửi lệnh thu giọng. Nếu kết quả giọng đến khi đang phân tích khung hình mới, giao diện chỉ chấp nhận nó sau khi cổng mặt xác nhận lại cùng người và cùng phiên. Mất mặt, nhiều mặt, tên không xác định, đổi người, spoof, làm mới camera hoặc kết thúc phiên hủy yêu cầu đang chờ. Emotion vẫn dùng cho phần hiển thị.

Một subprocess trong `.venv-voice` kiểm tra checksum, phiên bản và ngưỡng `0.1328387753555281`, nạp mô hình RBF SVM một lần và chạy warm-up bằng WAV tổng hợp trước khi gửi trạng thái sẵn sàng. Luồng transport trao đổi JSON Lines qua stdin/stdout, mỗi frame tối đa 4096 byte và có ID đối chiếu. GUI chỉ gửi lệnh vào hàng đợi và kiểm tra phản hồi mà không đợi subprocess. Chẩn đoán qua stderr. Worker không mở cổng mạng. Timeout mặc định là 35 giây cho boot và 12 giây cho yêu cầu sau boot. Khi đóng cửa sổ, ứng dụng yêu cầu shutdown, rồi dừng tiến trình nếu quá thời hạn.

Worker trả trạng thái microphone, tìm và xóa hồ sơ, thu giọng, xác minh và quản lý enrollment. Nó chỉ chạy một thao tác tại một thời điểm. Khóa tệp trong thư mục demo ngăn hai phiên cùng dùng microphone qua worker. Khi thu, mỗi lệnh lấy đúng bốn giây mẫu mono, có kiểm tra hủy giữa các lần đọc. Ba vector hợp lệ chỉ được lưu sau xác nhận đồng ý và sau khi GUI xác nhận cổng mặt vẫn hợp lệ. Khóa lưu trữ lấy từ ID gốc của Face Gallery và dấu thời gian tạo hồ sơ. Tên hiển thị chỉ dùng cho hiển thị và thông tin hồ sơ. Audio thô chỉ nằm trong bộ nhớ theo thời gian thao tác.

## Checklist kiểm thử tích hợp với người thật

1. Mở Terminal và chạy ứng dụng với webcam. Cấp quyền Camera và Microphone cho ứng dụng khởi chạy khi macOS hỏi. Trong khung Speaker Verification, kiểm tra trạng thái worker và dùng **Check mic** để cập nhật sau khi cấp quyền.
2. Đăng ký mặt mới của một người đồng ý tham gia bằng **Developer Mode → Register new person** theo hướng dẫn năm tư thế của nhóm.
3. Bấm **Start session**, giữ một mặt trước webcam cho đến khi thấy ID đúng và trạng thái hồ sơ giọng nói. Bấm **Enroll voice**, đọc nội dung đồng ý và thu ba mẫu bốn giây. Thử im lặng một mẫu, xác nhận trạng thái **Invalid Audio**, rồi thu lại đúng mẫu đó. Kiểm tra tùy chọn hủy trước khi lưu.
4. Đọc câu mới bằng tiếng Anh và tiếng Việt. Ghi score SVM, quyết định và điều kiện môi trường. Điểm SVM là điểm quyết định, không phải xác suất. Chế độ thử nghiệm chỉ thành công khi mặt khớp, liveness đạt và voice khớp đồng thời với cùng ID.
5. Khi thu xác minh, thử ra khỏi khung hình, xuất hiện thêm một người, chuyển mặt hoặc kết thúc phiên. Kết quả giọng đến muộn phải bị loại. Để kiểm thử voice mismatch riêng, giữ mặt đã đăng ký trong khung hình và nhờ một người thứ hai đồng ý tham gia nói ngoài khung hình. Ghi kết quả thực tế, kể cả trường hợp mô hình khớp sai.
6. Bấm **Delete voice** với đúng mặt đã xác minh rồi kiểm tra hồ sơ trở về Missing. Xác nhận thư mục thử nghiệm không sinh cơ sở dữ liệu điểm danh. Xóa voice trước khi dùng **Clear local profiles** nếu muốn xóa cả hai loại hồ sơ.

## Chạy lại regression

```sh
FA_NATIVE_ATTENDANCE_TESTS=1 \
FA_FACE_CHECKPOINT="$PWD/artifacts/models/recognition/face-recognition-resnet18.pt" \
FA_LIVENESS_RELEASE="$PWD/artifacts/models/liveness/liveness-inference.pt" \
FA_LIVENESS_YUNET="$PWD/artifacts/detectors/face_detection_yunet_2023mar.onnx" \
PYTHONPATH=src .venv-face/bin/python -B -m unittest discover -s tests -t . -v
```

## Bằng chứng và giới hạn

Regression trên macOS ARM64 ghi nhận 898 bài đạt và 6 bài bỏ qua ở baseline, 919 bài đạt và 6 bài bỏ qua ở bản tích hợp. Bộ voice độc lập đạt 5/5 bài và đối chiếu Windows–macOS.

Số đo trên MacBook Air M1, Python ARM64 3.13.17:

| Phép đo | Số lượt | Trung vị |
| --- | ---: | ---: |
| Mở tiến trình đến Ready, cache JIT trống | 3 | 7,302 giây |
| Mở tiến trình đến Ready, cache JIT đã có | 3 | 1,447 giây |
| Warm inference | 30 | 3,349 ms |
| Yêu cầu xác minh WAV tổng hợp qua IPC | 30 | 4,281 ms |
| Phần thời gian ngoài worker của yêu cầu xác minh | 30 | 0,099 ms |

Nguồn thu mô phỏng có thời gian chờ bốn giây trả về sau 4,006 giây; toàn bộ yêu cầu mất 4,017 giây. Đo IPC từ khi transport gửi lệnh tới khi nhận phản hồi. Độ trễ vòng lặp Tk và tải khi camera chạy chưa nằm trong các số đo này.


- Số liệu worker nằm trong `phase2-evidence/worker-latency.json`. Log chạy cục bộ được Git bỏ qua. Có thể chạy lại số đo bằng `PYTHONPATH=src:. .venv-face/bin/python -B scripts/measure_phase2_worker.py`. Bài đo thay nguồn thu bằng WAV tổng hợp, giữ nguyên giao thức, worker và mô hình. Thời gian đợi bốn giây là mô phỏng, còn thời gian xin quyền và thu âm vật lý cần đo trong phiên có người tham gia.
- Kiểm tra microphone vật lý độc lập trên Mac do chủ dự án báo cáo đã đạt enrollment ba mẫu và hai lượt genuine. Kiểm thử impostor vật lý trên Mac được chủ dự án hoãn. Tích hợp Face + Voice với người thật chưa được đo.
- FAR của thử nghiệm voice độc lập do chủ dự án cung cấp là **15,50%**. Prototype chưa đủ bằng chứng để triển khai xác thực sinh trắc học. Cổng liveness thuộc luồng Face, voice dùng SVM đóng băng và không xử lý speech liveness. Chưa đo FAR/FRR kết hợp.
- Sau khi mất worker, kết quả thất bại an toàn. Mở lại ứng dụng để khởi động worker mới. Hồ sơ giọng nói vẫn là dữ liệu sinh trắc học cục bộ. Xóa từng hồ sơ trong giao diện trước khi xóa mặt. Nếu toàn bộ gallery mặt đã bị xóa, bản demo không còn ánh xạ để chọn xóa từng voice cũ.

Bản sao bundle cũng chạy độc lập bằng `../.venv-voice/bin/python -B -m outputs.phase11.portability_probe` từ thư mục `voice_runtime`.

Log phân giải wheel trong bundle đã ẩn đường dẫn thư mục người dùng trước khi công bố. Bản tích hợp cập nhật SHA-256 của riêng log đó. Model, mã tiền xử lý, ngưỡng và các wheel giữ nguyên checksum.
