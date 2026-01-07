# Script R challenge 2024-2025
# Majeure SD, UP2 : apprentissage statistique
# Techniques de Régression pour la prédiction
library(glmnet)
library(caret)
library(xgboost)

# 0. Données d'apprentissage

data <- read.table(file="data.txt", header=TRUE)
y <- data[,1]             # réponse
x <- data[,-1]            # matrice des prédicteurs
# Définir le pourcentage pour l'ensemble d'entraînement
set.seed(123)  # Fixer une graine pour la reproductibilité
train_ratio <- 0.8

# Générer les indices pour l'ensemble d'entraînement
train_indices <- sample(1:nrow(data), size = floor(train_ratio * nrow(data)))

# Créer les ensembles d'entraînement et de test
train_data <- data[train_indices, ]
test_data <- data[-train_indices, ]

# donnée test challenge
data_test <- read.table(file="Xtest.txt", header=TRUE)
data_test_processed <- as.matrix(data_test)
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
cv_fit <- cv.glmnet(X_train, y_train, alpha = 1, grouped = FALSE, nfolds = 10)
# Visualiser le choix de lambda
plot(cv_fit, main = "Choix de lambda pour Lasso")
# Récupérer le lambda optimal
lambda_optimal <- cv_fit$lambda.min
cat("Lambda optimal :", lambda_optimal, "\n")
# RMSE basé sur la validation croisée
rmsep_lasso <- sqrt(min(cv_fit$cvm))
cat("RMSEP (Validation croisée) :", rmsep_lasso, "\n")

# Entraîner le modèle Lasso avec le lambda optimal
lasso_model <- glmnet(X_train, y_train, alpha = 1, lambda = lambda_optimal)
# Prédictions sur l'ensemble de test
predictions <- predict(lasso_model, newx = X_test)
# Calculer le RMSE sur l'ensemble de test
rmse_test <- sqrt(mean((y_test - predictions)^2))
cat("RMSE sur l'ensemble de test :", rmse_test, "\n")

#Valeur lambda 1se:
cv_fit <- cv.glmnet(X_train, y_train, alpha = 1, grouped = FALSE, nfolds = 10)
# Visualiser le choix de lambda
plot(cv_fit, main = "Choix de lambda pour Lasso")
# Récupérer le lambda 1se
lambda_1se <- cv_fit$lambda.1se
cat("Lambda 1se :", lambda_1se, "\n")
# RMSE basé sur la validation croisée pour lambda 1se
rmsep_lasso_1se <- sqrt(cv_fit$cvm[cv_fit$lambda == lambda_1se])
cat("RMSEP (Validation croisée, lambda 1se) :", rmsep_lasso_1se, "\n")

# Entraîner le modèle Lasso avec le lambda 1se
lasso_model <- glmnet(X_train, y_train, alpha = 1, lambda = lambda_1se)
# Prédictions sur l'ensemble de test
predictions <- predict(lasso_model, newx = X_test)
# Calculer le RMSE sur l'ensemble de test
rmse_test <- sqrt(mean((y_test - predictions)^2))
cat("RMSE sur l'ensemble de test :", rmse_test, "\n")

# XgBOOST:
# Séparer les features et les labels
X_train <- as.matrix(train_data[, -1])  
y_train <- train_data[,1]             
X_test <- as.matrix(test_data[, -1])
y_test <- test_data[, 1]
# Convertir en objets DMatrix pour XGBoost
dtrain <- xgb.DMatrix(data = X_train, label = y_train)
dtest <- xgb.DMatrix(data = X_test, label = y_test)
dtest_new <- xgb.DMatrix(data = data_test_processed)

# Définir les hyperparamètres initiaux
params <- list(
  objective = "reg:squarederror",  # Régression (erreur quadratique moyenne)
  eval_metric = "rmse",           # Évaluer avec le RMSE
  eta = 0.05,                     # Learning rate initial
  max_depth = 5,                  # Profondeur maximale des arbres
  subsample = 0.7,                # Fraction des données utilisées pour chaque arbre
  colsample_bytree = 0.7,         # Fraction des colonnes utilisées pour chaque arbre
  lambda = 1,                     # L2 regularization
  alpha = 0                       # L1 regularization                                
)
# Validation croisée avec XGBoost
cv_results <- xgb.cv(
  params = params,
  data = dtrain,
  nrounds = 1000,                   # Nombre maximal d'itérations
  nfold = 10,                       # 10-fold cross-validation
  early_stopping_rounds = 10,       # Arrêter si pas d'amélioration après 10 tours
  verbose = TRUE,  
)
# Meilleur nombre d'itérations et RMSE correspondant
best_nrounds <- cv_results$best_iteration
best_rmse <- cv_results$evaluation_log$test_rmse_mean[best_nrounds]

cat("Meilleur nombre d'itérations :", best_nrounds, "\n")
cat("Meilleur RMSE (CV) :", best_rmse, "\n")


# Entraîner le modèle final avec le meilleur nombre d'itérations
final_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 220,
  verbose = TRUE
)
# Prédictions sur l'ensemble de test
predictions <- predict(final_model, newdata = dtest)
predictions_new <- predict(final_model, newdata = dtest_new)
print(predictions_new)

# Calcul et graphique des résidus 
residuals <- y_test - predictions
plot(residuals, 
     main = "Résidus vs Index", 
     xlab = "Index", 
     ylab = "Résidus", 
     type = "p")
abline(h = 0, col = "red", lwd = 2)

# Calculer le RMSE sur l'ensemble de test
rmse_test <- sqrt(mean((y_test - predictions)^2))
cat("RMSE sur l'ensemble de test :", rmse_test, "\n")

# Sauvegarder les prédictions dans un fichier texte
write.table(predictions_new, "predictions_new_output.txt", row.names = FALSE, col.names = FALSE, quote = FALSE)

cat("Les prédictions ont été sauvegardées dans 'predictions_new_output.txt'\n")

# Lightgbm
# Convertir les données en format LightGBM
train_lgb <- lgb.Dataset(data = X_train, label = y_train)
test_lgb <- lgb.Dataset(data = X_test, label = y_test, free_raw_data = FALSE)
# Définir les hyperparamètres initiaux
params <- list(
  objective = "regression",     # Régression
  metric = "rmse",              # Mesure d'évaluation
  learning_rate = 0.01,          # Taux d'apprentissage
  num_leaves = 60,              # Nombre de feuilles dans l'arbre
  max_depth = -1,               # Profondeur maximale (illimitée par défaut)
  min_data_in_leaf = 15,        # Données minimales par feuille
  feature_fraction = 0.7,       # Fraction de colonnes utilisées
  bagging_fraction = 0.7,       # Fraction de lignes utilisées
  bagging_freq = 5              # Fréquence de bagging
)
# Effectuer une validation croisée pour ajuster les paramètres
cv_results <- lgb.cv(
  params = params,
  data = train_lgb,
  nrounds = 1000,                   # Nombre maximal d'itérations
  nfold = 10,                        # 5-fold cross-validation
  early_stopping_rounds = 10,       # Arrêter si pas d'amélioration après 10 itérations
  verbose = 1
)
# Meilleur nombre d'itérations et RMSE optimal
best_nrounds <- cv_results$best_iter
optimal_rmse <- min(unlist(cv_results$record_evals$valid$rmse$eval))  # RMSE optimal  # RMSE optimal
cat("Meilleur nombre d'itérations :", best_nrounds, "\n")
cat("RMSE optimal (validation croisée) :", optimal_rmse, "\n")


# Entraîner le modèle avec le meilleur nombre d'itérations
final_model <- lgb.train(
  params = params,
  data = train_lgb,
  nrounds = best_nrounds,
  verbose = 1
)
# Prédictions sur l'ensemble de test
predictions <- predict(final_model, X_test)
# Calculer le RMSE sur l'ensemble de test
rmse_test <- sqrt(mean((y_test - predictions)^2))
cat("RMSE sur l'ensemble de test :", rmse_test, "\n")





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
