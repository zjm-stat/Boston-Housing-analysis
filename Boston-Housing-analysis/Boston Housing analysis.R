# 1. 加载包
library(MASS)        # 数据集
library(ggplot2)     # 可视化
library(corrplot)    # 相关性热图
library(glmnet)      # 岭回归 & Lasso
library(caret)       # 数据集切分 & 评估

# 2. 数据加载
data("Boston")
df <- Boston

# 3. 描述性统计
summary(df)

# 4. 相关性分析
corr_matrix <- cor(df)
corrplot(corr_matrix, method = "color", type = "upper", tl.cex = 0.7)

# 5. 切分训练集和测试集
set.seed(42)
trainIndex <- createDataPartition(df$medv, p = 0.8, list = FALSE)
train <- df[trainIndex, ]
test <- df[-trainIndex, ]

# 6. 多元线性回归
lm_model <- lm(medv ~ ., data = train)
summary(lm_model)  # 显著性检验

# 7. 模型预测
lm_pred <- predict(lm_model, newdata = test)
lm_rmse <- sqrt(mean((test$medv - lm_pred)^2))
lm_r2 <- cor(test$medv, lm_pred)^2

# 8. 岭回归
x_train <- as.matrix(train[, -14])
y_train <- train$medv
x_test <- as.matrix(test[, -14])
y_test <- test$medv

ridge_model <- cv.glmnet(x_train, y_train, alpha = 0)  # alpha=0 岭回归
ridge_pred <- predict(ridge_model, s = ridge_model$lambda.min, newx = x_test)
ridge_rmse <- sqrt(mean((y_test - ridge_pred)^2))
ridge_r2 <- cor(y_test, ridge_pred)^2

# 9. Lasso 回归
lasso_model <- cv.glmnet(x_train, y_train, alpha = 1)  # alpha=1 Lasso
lasso_pred <- predict(lasso_model, s = lasso_model$lambda.min, newx = x_test)
lasso_rmse <- sqrt(mean((y_test - lasso_pred)^2))
lasso_r2 <- cor(y_test, lasso_pred)^2

# 10. 模型性能对比
results <- data.frame(
  Model = c("Linear Regression", "Ridge Regression", "Lasso Regression"),
  RMSE = c(lm_rmse, ridge_rmse, lasso_rmse),
  R2 = c(lm_r2, ridge_r2, lasso_r2)
)
print(results)

