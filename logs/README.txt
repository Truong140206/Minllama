Log của phần nâng cao (đi kèm 24022480-report.pdf). Các file .log là output của
run_advanced.py, dòng "args" ở đầu mỗi lần chạy ghi đầy đủ tham số.

run_advanced.log
    Output khi chạy "bash run_advanced.sh" trên RTX 5090. Lần chạy này cho ra đúng bốn file
    *-advanced-output.txt của bài nộp và bốn file *-zeroshot-output.txt trong thư mục này.

results-finetune.txt, results-zeroshot.txt
    Tóm tắt các lần chạy trong experiments/, mỗi lần một dòng: kết quả ensemble dev / test,
    sau đó là trung bình (độ lệch chuẩn) của các mô hình đơn. Với CFIMDB chỉ số dev có ý
    nghĩa vì tập test không có nhãn.

experiments/
    Các lần chạy khác được nhắc trong báo cáo, đều trên RTX 5090.

    Bảng 2 (finetune), SST
      dòng 1          abl-sst-none-last
      dòng 2          abl-sst-causal-last
      dòng 3          ms-D-plain (một seed: sst-D-causal-last-lr5e5)
      dòng 4          ms5-J-drop-rdrop (5 seed), ms-J-drop-rdrop (3 seed)
      dòng 5          ms-J-tapt3-both (3 seed); 5 seed thì ở run_advanced.log
      dòng 3 + continued pretraining: ms-D-tapt3-both (3 seed), sst-M-tapt3-both (một seed);
                      chỉ dùng text của SST: sst-L-tapt3
    Bảng 2, CFIMDB
      dòng 3          ms5-cf-causal
      bỏ mask         abl-cf-none-last; với lr 5e-5: cf-D-none-lr5e5
      dòng 5          run_advanced.log
    Đã thử nhưng không dùng
      mean pooling    sst-F-causal-mean-lr5e5; nối cả hai: sst-H-causal-lastmean-lr5e5
      hai chiều       ms-G-bidir-mean-drop-rdrop
      lr 1e-4         sst-E-causal-last-lr1e4
      label smoothing ms-K-drop-ls; weight decay: sst-N-wd001
      khởi tạo CFIMDB từ mô hình SST: ms5-cf-from-sst-J, ms5-cf-from-sst-J-tapt
    Bảng 3 (zero-shot)
      dòng 2          zs-sst-none, zs-cfimdb-none
      dòng 3          zsp1-sst-none, zsp1-cfimdb-none (cũng có trong run_advanced.log)
      hiệu chỉnh điểm zs-*-cf (trừ điểm trên prompt không có review),
                      *-batch (trừ điểm trung bình trên cả tập)
      chiều ngược lại zs-*-channel-*
      prompt khác     zsp2 ... zsp5, câu kết thúc prompt ghi trong results-zeroshot.txt

    Các log còn lại là những lần chạy thử trước đó với một hoặc ba seed.

setup-env/
    Chạy lại với các phiên bản thư viện trong setup.sh (PyTorch 2.1.2) trên RTX 4070 8 GB.
      ms5-J-drop-rdrop.log           dòng 4 của Bảng 2 (SST)
      ms5-J-tapt3-both-lm16.log      lệnh SST trong run_advanced.sh với LM_BATCH_SIZE=16
      ms5-cf-tapt3-both-lm16.log     lệnh CFIMDB trong run_advanced.sh với LM_BATCH_SIZE=16
