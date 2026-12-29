# Copy the best model weights safely / 가장 좋은 모델 가중치를 안전하게 복사하기 위해 사용
import copy

# Tensor operations and training utilities / 텐서 연산과 학습 도구
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# GRU model defined in this project / 이 프로젝트에서 정의한 GRU 모델
from src.gru import GRUModel


# Train a GRU with early stopping and restore the weights with the lowest validation loss / 조기 종료를 적용해 GRU를 학습하고, 검증 손실이 가장 낮았던 가중치를 되돌림
def train_gru(X_train, y_train, X_val, y_val, seed, cfg):
    # Read the GRU hyperparameters from the config / config에서 GRU 설정값을 읽음
    gru_cfg = cfg["models"]["gru"]

    # Convert NumPy arrays to float32 tensors / NumPy 배열을 float32 텐서로 변환
    X_train_tensor = torch.from_numpy(X_train).float()
    y_train_tensor = torch.from_numpy(y_train).float()
    X_val_tensor = torch.from_numpy(X_val).float()
    y_val_tensor = torch.from_numpy(y_val).float()

    # Serve training windows in random batches / 학습 윈도를 무작위 순서의 배치로 제공
    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor), batch_size=gru_cfg["batch_size"], shuffle=True
    )
    # Serve validation windows in their original order / 검증 윈도를 원래 순서대로 제공
    val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=gru_cfg["batch_size"])

    # Fix the seed so weights and batch order are reproducible / 초기 가중치와 배치 순서가 재현되도록 seed를 고정
    torch.manual_seed(seed)
    # Take the number of variables and the horizon from the data shapes / 변수 개수와 예측 길이를 데이터 크기에서 가져옴
    model = GRUModel(input_size=X_train.shape[2], hidden_size=gru_cfg["hidden_size"], H=y_train.shape[1])

    # Use mean squared error as the loss / 평균제곱오차를 손실 함수로 사용
    criterion = nn.MSELoss()
    # Update the weights with Adam / Adam으로 가중치를 갱신
    optimizer = torch.optim.Adam(model.parameters(), lr=gru_cfg["lr"])

    # Store the loss of every epoch for the loss curves / 손실 곡선을 위해 epoch별 손실을 저장
    train_losses, val_losses = [], []
    # Start from infinity so the first epoch always becomes the best / 첫 epoch이 항상 최적으로 기록되도록 무한대에서 시작
    best_val_loss = float("inf")
    # Keep the weights of the best epoch / 가장 좋은 epoch의 가중치를 보관
    best_state = None
    # Keep the index of the best epoch for early stopping / 조기 종료 판단을 위해 가장 좋은 epoch 번호를 보관
    best_epoch = 0

    # Repeat up to the maximum number of epochs / 최대 epoch 수까지 반복
    for epoch in range(gru_cfg["epochs"]):
        # Switch to training mode / 학습 모드로 전환
        model.train()
        # Reset the accumulated training loss / 누적 학습 손실을 초기화
        train_loss = 0
        # Go through the training set one batch at a time / 학습 데이터를 배치 단위로 처리
        for X_batch, y_batch in train_loader:
            # Clear the gradients of the previous batch / 이전 배치의 기울기를 초기화
            optimizer.zero_grad()
            # Predict and compute the loss / 예측하고 손실을 계산
            loss = criterion(model(X_batch), y_batch)
            # Compute the gradients by backpropagation / 역전파로 기울기를 계산
            loss.backward()
            # Update the weights / 가중치를 갱신
            optimizer.step()
            # Weight by batch size because the last batch is smaller / 마지막 배치가 작으므로 배치 크기만큼 가중하여 누적
            train_loss += loss.item() * len(X_batch)

        # Switch to evaluation mode / 평가 모드로 전환
        model.eval()
        # Reset the accumulated validation loss / 누적 검증 손실을 초기화
        val_loss = 0
        # Disable gradient tracking because the weights are not updated / 가중치를 갱신하지 않으므로 기울기 추적을 끔
        with torch.no_grad():
            # Go through the validation set one batch at a time / 검증 데이터를 배치 단위로 처리
            for X_batch, y_batch in val_loader:
                # Accumulate the validation loss weighted by batch size / 배치 크기만큼 가중하여 검증 손실을 누적
                val_loss += criterion(model(X_batch), y_batch).item() * len(X_batch)

        # Record the average loss per window / 윈도당 평균 손실을 기록
        train_losses.append(train_loss / len(X_train))
        val_losses.append(val_loss / len(X_val))

        # Check whether this epoch has the lowest validation loss so far / 지금까지 가장 낮은 검증 손실인지 확인
        if val_losses[-1] < best_val_loss:
            # Update the lowest validation loss / 가장 낮은 검증 손실을 갱신
            best_val_loss = val_losses[-1]
            # Copy the weights because later updates would overwrite them / 이후 학습에서 덮어써지지 않도록 가중치를 복사
            best_state = copy.deepcopy(model.state_dict())
            # Remember when the best epoch occurred / 가장 좋은 epoch 번호를 기록
            best_epoch = epoch

        # Stop if the validation loss has not improved for patience epochs / patience번 동안 나아지지 않으면 중단
        if epoch - best_epoch >= gru_cfg["patience"]:
            break

    # Restore the weights of the best epoch / 가장 좋았던 epoch의 가중치를 복원
    model.load_state_dict(best_state)

    # Return the best model and the loss history / 최적 모델과 손실 기록을 반환
    return model, train_losses, val_losses