library(keras)
library(data.table)

#==================== Load & Prepare Data ====================
df <- fread("train.csv")

# Labels: argmax(Ch1..Ch4) - 1
df$label <- max.col(df[, .(Ch1, Ch2, Ch3, Ch4)]) - 1

X <- df[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4", "label"), with = FALSE]
y <- to_categorical(df$label, num_classes = 4)

X_numeric <- data.frame(lapply(X, function(col) {
  if (is.character(col) || is.factor(col)) as.numeric(as.factor(col)) else col
}))
X_numeric[is.na(X_numeric)] <- 0  # Safety for any surprise NA

safe_scale <- function(mat) {
  means <- apply(mat, 2, mean)
  sds <- apply(mat, 2, sd)
  sds[sds == 0] <- 1
  scale(mat, center = means, scale = sds)
}

X_matrix <- safe_scale(as.matrix(X_numeric))

#==================== Build Model ====================
model <- keras_model_sequential() %>%
  layer_dense(units = 256, activation = "relu", input_shape = ncol(X_matrix)) %>%
  layer_dropout(rate = 0.4) %>%
  layer_dense(units = 128, activation = "relu") %>%
  layer_dropout(rate = 0.3) %>%
  layer_dense(units = 64, activation = "relu") %>%
  layer_dense(units = 4, activation = "softmax")

model %>% compile(
  loss = "categorical_crossentropy",
  optimizer = optimizer_adam(learning_rate = 0.001),
  metrics = "accuracy"
)

#==================== Train ====================
history <- model %>% fit(
  x = X_matrix,
  y = y,
  epochs = 50,
  batch_size = 64,
  validation_split = 0.2,
  callbacks = list(callback_early_stopping(patience = 5, restore_best_weights = TRUE))
)

plot(history)

# =================== Test ======================

test <- fread("test.csv")
# Reuse exact training columns for consistency
X_test <- test[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4"), with = FALSE]
X_test_numeric <- data.frame(lapply(X_test, function(col) {
  if (is.character(col) || is.factor(col)) as.numeric(as.factor(col)) else col
}))
X_test_numeric[is.na(X_test_numeric)] <- 0  # Fix NAs from factor conversion

safe_scale <- function(mat) {
  means <- apply(mat, 2, mean)
  sds <- apply(mat, 2, sd)
  sds[sds == 0] <- 1
  scale(mat, center = means, scale = sds)
}

X_test_matrix <- safe_scale(as.matrix(X_test_numeric))

pred_probs <- predict(model, X_test_matrix)
pred_probs <- pred_probs / rowSums(pred_probs)

submission <- data.table(
  No = test$No,
  Ch1 = pred_probs[, 1],
  Ch2 = pred_probs[, 2],
  Ch3 = pred_probs[, 3],
  Ch4 = pred_probs[, 4]
)
fwrite(submission, "URS_NN.csv")

# ==================== Submission ===============

test2024 <- fread("test2024.csv")

X_test2024 <- test2024[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4"), with = FALSE]
X_test2024_numeric <- data.frame(lapply(X_test2024, function(col) {
  if (is.character(col) || is.factor(col)) as.numeric(as.factor(col)) else col
}))
X_test2024_numeric[is.na(X_test2024_numeric)] <- 0

safe_scale2024 <- function(mat) {
  means <- apply(mat, 2, mean)
  sds <- apply(mat, 2, sd)
  sds[sds == 0] <- 1
  scale(mat, center = means, scale = sds)
}

X_test2024_matrix <- safe_scale2024(as.matrix(X_test2024_numeric))
pred_probs2024 <- predict(model, X_test2024_matrix)
pred_probs2024 <- pred_probs2024 / rowSums(pred_probs2024)

submission2024 <- data.table(
  No = test2024$No,
  Ch1 = pred_probs2024[, 1],
  Ch2 = pred_probs2024[, 2],
  Ch3 = pred_probs2024[, 3],
  Ch4 = pred_probs2024[, 4]
)

fwrite(submission2024, "URS_NN_submission.csv")
