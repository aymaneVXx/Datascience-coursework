# Script R challenge 2024-2025
# Majeure SD, UP2 : apprentissage statistique
# Techniques de Régression pour la prédiction
library(glmnet)
library(caret)
library(xgboost)
library(keras)
install_keras()
# 0. Données d'apprentissage

data <- read.table(file="data.txt", header=TRUE)
y <- data[,1]             # réponse
x <- data[,-1]            # matrice des prédicteurs

data_test <- read.table(file="Xtest.txt", header=TRUE)
names(x[,1:5])            # noms des 5 premiers prédicteurs

n <- dim(data)[1]
p <- dim(data)[2] - 1     # p = nombre de prédicteurs > n

# 1. Prédiction par la moyenne (prédicteur constant)

prediction_constante <- mean(y)

plot(y, xlab="numéro d'observation")
abline(h=c(0, prediction_constante), lty=c(2,1), col=c("black","red"))
title('Prédiction par la moyenne')
grid()

RMSE_ref <- sd(y)         # écart-type de y
print(round(RMSE_ref,2))

# 2. Différentes techniques de régression

# Lasso et ridge:
X <- as.matrix(x)
cv_fit <- cv.glmnet(X,y, alpha = 1, grouped = FALSE, nfolds =10)
plot(cv_fit, main = "Choix de lambda")
lambda_optimal = cv_fit$lambda.min
print(lambda_optimal)
print(min(cv_fit$cvm))
rmsep_lasso =sqrt(min(cv_fit$cvm))
print(rmsep_lasso)

#Valeur manuelle:
# Ajuster le modèle avec validation croisée
cv_fit <- cv.glmnet(X,y, alpha = 1, nfolds =10)
plot(cv_fit, main = "Choix de lambda")
# Extraire la valeur optimale de lambda (1-SE rule)
lambda_optimal <- cv_fit$lambda.1se
print(paste("Lambda optimal (1-SE):", lambda_optimal))
# Calculer le RMSE associé à lambda.1se
rmsep_lasso <- sqrt(cv_fit$cvm[cv_fit$lambda == lambda_optimal])
print(paste("RMSE associé à lambda.1se:", rmsep_lasso))

# XgBOOST:
dtrain <- xgb.DMatrix(data = X, label = y)
# Définir les hyperparamètres initiaux
params <- list(
  objective = "reg:squarederror",  # Régression (erreur quadratique moyenne)
  eval_metric = "rmse",           # Évaluer avec le RMSE
  eta = 0.01,                      # Learning rate initial
  max_depth = 6,                  # Profondeur maximale des arbres
  subsample = 0.8,                # Fraction des données utilisées pour chaque arbre
  colsample_bytree = 0.8          # Fraction des colonnes utilisées pour chaque arbre
)

# Validation croisée avec XGBoost
cv_results <- xgb.cv(
  params = params,
  data = dtrain,
  nrounds = 1000,         # Nombre maximal d'itérations
  nfold = 10,              # 5-fold cross-validation
  early_stopping_rounds = 10,  # Arrêter si pas d'amélioration après 10 tours
  verbose = TRUE
)

# Afficher le nombre optimal d'itérations et le RMSE correspondant
best_nrounds <- cv_results$best_iteration
best_rmse <- cv_results$evaluation_log$test_rmse_mean[best_nrounds]

cat("Meilleur nombre d'itérations :", best_nrounds, "\n")
cat("Meilleur RMSE :", best_rmse, "\n")

#Réseaux de neuronnes
# Définir la structure du réseau
model <- keras_model_sequential() %>%
  layer_dense(units = 128, activation = "relu", input_shape = ncol(X_normalized)) %>%
  layer_dense(units = 64, activation = "relu") %>%
  layer_dense(units = 1, activation = "linear")  # Couche de sortie (1 neurone pour la régression)

# Compiler le modèle
model %>% compile(
  optimizer = "adam",                    # Optimiseur Adam
  loss = "mean_squared_error",           # Fonction de perte pour la régression
  metrics = c("mean_squared_error")      # Évaluation du MSE
)
# Diviser les données en ensemble d'entraînement et de validation
set.seed(123)  # Pour reproductibilité
train_indices <- sample(1:nrow(X_normalized), size = 0.8 * nrow(X_normalized))
X_train <- X_normalized[train_indices, ]
y_train <- y[train_indices]
X_val <- X_normalized[-train_indices, ]
y_val <- y[-train_indices]

# Entraîner le modèle
history <- model %>% fit(
  x = X_train, y = y_train,
  epochs = 100,                      # Nombre d'époques (itérations complètes sur les données)
  batch_size = 32,                   # Taille des mini-lots
  validation_data = list(X_val, y_val),  # Données de validation
  verbose = 1                        # Afficher les progrès
)
# Prédire sur les données de validation
y_pred <- model %>% predict(X_val)

# Calculer le RMSE
rmse <- sqrt(mean((y_val - y_pred)^2))
cat("RMSE sur les données de validation :", rmse, "\n")






# 3. Prédictions associées au prédicteur constant (ne tient pas compte des prédicteurs) 

# Données test pour le calcul des prédictions demandées dans le challenge

Xnew <- read.table(file="Xtest.txt", header=TRUE)
head(Xnew[,1:8])   # pour vérifier la bonne lecture des données test

n.test <- dim(Xnew)[1] # nombre de prédictions à faire

predictions <- matrix(0, ncol=1, nrow=n.test) # initialisation
for (k in 1:n.test){
  predictions[k] <- prediction_constante
}

# Fichier texte des prédictions 

write.table(predictions, row.names=FALSE, col.names=FALSE,
            file="BAY_Xavier.txt")

# S'assurer que ce fichier a le bon format en l'ouvrant avec un éditeur
# de texte quelconque et le déposer sur Campus
