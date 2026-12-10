library(keras)
library(data.table)

# ===== Load & Preprocess Training Data =====
df <- fread("train.csv")
df$label <- max.col(df[, .(Ch1, Ch2, Ch3, Ch4)]) - 1
X <- df[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4", "label"), with = FALSE]
y <- to_categorical(df$label, num_classes = 4)

X_numeric <- data.frame(lapply(X, function(col) {
  if (is.character(col) || is.factor(col)) as.numeric(as.factor(col)) else col
}))
X_numeric[is.na(X_numeric)] <- 0

safe_scale <- function(mat) {
  means <- apply(mat, 2, mean)
  sds <- apply(mat, 2, sd)
  sds[sds == 0] <- 1
  scale(mat, center = means, scale = sds)
}
X_matrix <- safe_scale(as.matrix(X_numeric))

# ===== Build Final Model (based on tuned parameters) =====
model <- keras_model_sequential() %>%
  layer_dense(units = 128, activation = "elu",
              kernel_initializer = "glorot_uniform",
              kernel_regularizer = regularizer_l2(1e-6),
              input_shape = ncol(X_matrix)) %>%
  layer_batch_normalization() %>%
  layer_dropout(rate = 0.4) %>%
  
  layer_dense(units = 64, activation = "elu",
              kernel_initializer = "glorot_uniform",
              kernel_regularizer = regularizer_l2(1e-6)) %>%
  layer_batch_normalization() %>%
  layer_dropout(rate = 0.3) %>%
  
  layer_dense(units = 32, activation = "elu",
              kernel_initializer = "glorot_uniform",
              kernel_regularizer = regularizer_l2(1e-6)) %>%
  layer_dropout(rate = 0.1) %>%
  
  layer_dense(units = 4, activation = "softmax")

model %>% compile(
  loss = "categorical_crossentropy",
  optimizer = optimizer_adam(learning_rate = 5e-4),
  metrics = "accuracy"
)

# ===== Train on Full Data =====
model %>% fit(
  x = X_matrix,
  y = y,
  epochs = 70,
  batch_size = 32,
  verbose = 1
)

# ===== Load & Preprocess Test Data =====
test <- fread("test.csv")
X_test <- test[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4"), with = FALSE]
X_test_numeric <- data.frame(lapply(X_test, function(col) {
  if (is.character(col) || is.factor(col)) as.numeric(as.factor(col)) else col
}))
X_test_numeric[is.na(X_test_numeric)] <- 0
X_test_matrix <- safe_scale(as.matrix(X_test_numeric))

# ===== Predict =====
pred_probs <- predict(model, X_test_matrix)
pred_probs <- pred_probs / rowSums(pred_probs)

# ===== Create Submission File =====
submission <- data.table(
  No = test$No,
  Ch1 = pred_probs[, 1],
  Ch2 = pred_probs[, 2],
  Ch3 = pred_probs[, 3],
  Ch4 = pred_probs[, 4]
)

fwrite(submission, "testNN.csv")
