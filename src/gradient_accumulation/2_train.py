
from gradient_accumulation.train_A import train_eval_A
from gradient_accumulation.train_B import train_eval_B
from gradient_accumulation.train_C import train_eval_C
from gradient_accumulation.model import load_model

print("모델 A 학습")
A_step_count, A_correct, A_total, _ = train_eval_A()
print("모델 A 학습")
B_step_count, B_correct, B_total, _ = train_eval_B()
print("모델 A 학습")
C_step_count, C_correct, C_total, _ = train_eval_C()

W_A = load_model("A_first_32_train").conv1.weight.detach()
W_B = load_model("B_first_32_train").conv1.weight.detach()
W_C = load_model("C_first_32_train").conv1.weight.detach()
diff_A_B = (W_A - W_B).abs().max()
diff_A_C = (W_A - W_C).abs().max()

print("방법\t첫32장 A와의 차이\t총 갱신 횟수\t정답 수/512\t정확도")
print(f"A\t0\t\t\t{A_step_count}\t\t{A_correct}/{A_total}\t\t{A_correct/A_total*100:.2f}%")
print(f"B\t{diff_A_B:.5e}\t\t{B_step_count}\t\t{B_correct}/{B_total}\t\t{B_correct/B_total*100:.2f}%")
print(f"C\t{diff_A_C:.5e}\t\t{C_step_count}\t\t{C_correct}/{C_total}\t\t{C_correct/C_total*100:.2f}%")


