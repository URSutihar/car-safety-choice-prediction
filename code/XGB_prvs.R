install.packages("xgboost")
install.packages("data.table")
library(xgboost)
library(data.table)

df <- fread("train.csv")

df$label <- max.col(df[, .(Ch1, Ch2, Ch3, Ch4)]) - 1

X <- df[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4", "label"), with = FALSE]
y <- df$label

X_numeric <- data.frame(lapply(X, function(col) {
  if (is.character(col) || is.factor(col)) {
    as.numeric(as.factor(col))
  } else {
    col
  }
}))
X_matrix <- as.matrix(X_numeric)

dtrain <- xgb.DMatrix(data = X_matrix, label = y)

params <- list(
  objective = "multi:softprob",
  num_class = 4, 
  colsample_bytree = 1.0,
  gamma = 2,
  learning_rate = 0.05,
  max_depth = 3,
  min_child_weight = 3,
  reg_alpha = 0.5,
  reg_lambda = 3,
  scale_pos_weight = 0.5186943620178042,
  subsample = 0.8,
  eval_metric = "mlogloss"
)

model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 100
)

test <- fread("test.csv")
X_test <- test[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4"), with = FALSE]

X_test_numeric <- data.frame(lapply(X_test, function(col) {
  if (is.character(col) || is.factor(col)) {
    as.numeric(as.factor(col))
  } else {
    col
  }
}))
X_test_matrix <- as.matrix(X_test_numeric)
dtest <- xgb.DMatrix(data = X_test_matrix)

pred <- predict(model, newdata = dtest)
pred_matrix <- matrix(pred, ncol = 4, byrow = TRUE)

submission <- data.table(
  No = test$No,
  Ch1 = pred_matrix[, 1],
  Ch2 = pred_matrix[, 2],
  Ch3 = pred_matrix[, 3],
  Ch4 = pred_matrix[, 4]
)
fwrite(submission, "xgb_URS.csv")

#================================================================

test2024 <- fread("test2024.csv")
X_test2024 <- test2024[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4"), with = FALSE]

X_test2024_numeric <- data.frame(lapply(X_test2024, function(col) {
  if (is.character(col) || is.factor(col)) {
    as.numeric(as.factor(col))
  } else {
    col
  }
}))
X_test2024_matrix <- as.matrix(X_test2024_numeric)
dtest2024 <- xgb.DMatrix(data = X_test2024_matrix)

pred_test2024 <- predict(model, newdata = dtest2024)
pred_matrix2024 <- matrix(pred_test2024, ncol = 4, byrow = TRUE)

submission2024 <- data.table(
  No = test2024$No,
  Ch1 = pred_matrix2024[, 1],
  Ch2 = pred_matrix2024[, 2],
  Ch3 = pred_matrix2024[, 3],
  Ch4 = pred_matrix2024[, 4]
)
fwrite(submission2024, "xgb_URS_prvs.csv")
