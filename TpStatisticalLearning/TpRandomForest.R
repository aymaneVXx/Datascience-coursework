# Nettoyer l'environnement
rm(list = ls())
#installer les bibliothèques nécessaires
install.packages(xgboost)
# Charger les bibliothèques nécessaires
library(ggplot2)
library(randomForest)
library(rpart)        
library(caret)        
library(pROC)
library(xgboost)
# Charger la base de données
tryCatch({
  df <- read.csv("6 car_evaluation.csv", sep = ";", stringsAsFactors = TRUE)
}, error = function(e) {
  message("Erreur:Impossible d'importer le fichier CSV. Veuillez vérifier s'il existe et s'il se trouve au bon emplacement.")
  stop(e)
})

# Séparation des données en ensemble d'entraînement et de test (70% entraînement, 30% test)
set.seed(123)  # Pour rendre les résultats reproductibles
trainIndex <- createDataPartition(df$class, p = 0.7, list = FALSE)
trainData <- df[trainIndex, ]
testData <- df[-trainIndex, ]

# Elaboration des paramètres optimisé:
# Optimisation n_tree par OOB (out-of-Bag):
# Entraîner un modèle de forêt aléatoire avec ntree = 1000:
rf_model <- randomForest(class ~ ., data = trainData, ntree = 1000, importance = TRUE)
print(rf_model)
# Extraire les erreurs OOB pour chaque nombre d'arbres
oob_error <- rf_model$err.rate[, "OOB"]
# Tracer l'erreur OOB en fonction du nombre d'arbres
plot(1:1000, oob_error, type = "l", col = "blue", 
     xlab = "Nombre d'arbres", ylab = "Erreur OOB", 
     main = "Erreur OOB en fonction du nombre d'arbres (ntree = 1000)")

# Créer une séquence de nombres d'arbres (ntree) de 50 à 1000 avec un pas de 50
n_tree_values <- seq(50, 1000, by = 50)
auc_values <- numeric(length(n_tree_values))
for (i in seq_along(n_tree_values)) {
  rf_model <- randomForest(class ~ ., data = trainData, ntree = n_tree_values[i], importance = TRUE)
  probs <- predict(rf_model, newdata = testData, type = "prob")
  roc_curve <- suppressMessages(roc(testData$class, probs[, "acc"]))  
  auc_values[i] <- auc(roc_curve)  
}
# Tracer la courbe de l'AUC en fonction du nombre d'arbres
plot(n_tree_values, auc_values, type = "o", col = "blue", 
     xlab = "Nombre d'arbres (ntree)", ylab = "AUC", 
     main = "AUC en fonction du nombre d'arbres dans la forêt aléatoire",
     pch = 16, lwd = 2)

#Optimisation de mtry par validation croisée:
tune_grid <- expand.grid(mtry = seq(1, 6, by = 1))  
# Créer un contrôle de validation croisée (ici 10-fold cross-validation)
train_control <- trainControl(method = "cv", number = 10)
# Entraîner le modèle en optimisant mtry avec ntree optimal fixé à 200
rf_model <- train(class ~ ., 
                  data = trainData, 
                  method = "rf", 
                  trControl = train_control, 
                  tuneGrid = tune_grid,  
                  ntree = 200,         
                  importance = TRUE)
print(rf_model)
cat("Le meilleur mtry trouvé par validation croisée est :", rf_model$bestTune$mtry, "\n")
# Tracer l'accuracy en fonction de mtry
plot(rf_model)

# Entraînement du modèle optimal avec mtry = 6 et ntree = 200:
rf_model_optimal <- randomForest(class ~ ., 
                                 data = trainData, 
                                 mtry = 6,        
                                 ntree = 200,     
                                 importance = TRUE)
rf_model_optimal
importance(rf_model_optimal)
varImpPlot(rf_model_optimal)
# Prédictions sur l'ensemble de test
rf_predictions <- predict(rf_model_optimal, newdata = testData)
# Matrice de confusion
conf_matrix <- confusionMatrix(rf_predictions, testData$class)
print(conf_matrix)
# Calculer l'accuracy globale
accuracy <- conf_matrix$overall["Accuracy"]
cat("L'accuracy du modèle est :", accuracy, "\n")

# ROC et AUC:
# Calculer les probabilités des classes pour la courbe ROC et l'AUC
rf_probabilities <- predict(rf_model_optimal, newdata = testData, type = "prob")
# Calculer la courbe ROC pour la classe positive (par exemple, "acc")
roc_curve <- suppressMessages(roc(testData$class, rf_probabilities[, "acc"]))
# Afficher l'AUC
auc_value <- auc(roc_curve)
cat("L'AUC du modèle est :", auc_value, "\n")
# Tracer la courbe ROC
plot(roc_curve, col = "blue", main = "Courbe ROC pour la forêt aléatoire (mtry = 6, ntree = 200)")

# Deuxième implémentation avec un modèle type boosting (algorithme xgboost):
# Convertir les données en une matrice de caractéristiques (sans la variable cible)
# Convertir les variables catégoriques en numérique avec one-hot encoding
train_matrix <- model.matrix(class ~ . - 1, data = trainData)  # One-hot encoding des variables catégoriques
test_matrix <- model.matrix(class ~ . - 1, data = testData)

# Convertir la variable cible en vecteur numérique (xgboost attend des labels numériques)
train_labels <- as.numeric(trainData$class) - 1  # Supposons que la classe "acc" = 1 et "unacc" = 0
test_labels <- as.numeric(testData$class) - 1    

# Créer les objets DMatrix pour xgboost
dtrain <- xgb.DMatrix(data = train_matrix, label = train_labels)
dtest <- xgb.DMatrix(data = test_matrix, label = test_labels)

# Définition des paramètres du modèle de boosting
params <- list(
  objective = "binary:logistic",  # Pour une classification binaire
  eval_metric = "auc",            # Utiliser AUC comme métrique
  max_depth = 6,                  # Profondeur maximale des arbres
  eta = 0.1,                      # Taux d'apprentissage 
  nthread = 2                     # Utiliser 2 threads(coeurs de processus) pour l'entraînement
)

# Entraîner le modèle avec 200 itérations (boosting rounds)
xgb_model <- xgb.train(params = params, 
                       data = dtrain, 
                       nrounds = 200, 
                       watchlist = list(train = dtrain),
                       verbose = 0)  # Ne pas afficher les détails à chaque itération

xgb_predictions_prob <- predict(xgb_model, newdata = dtest)
xgb_predictions_class <- ifelse(xgb_predictions_prob > 0.5, 1, 0)
# Matrice de confusion
conf_matrix <- confusionMatrix(factor(xgb_predictions_class), factor(test_labels))
print(conf_matrix)

# Calculer l'accuracy globale
accuracy <- conf_matrix$overall["Accuracy"]
cat("L'accuracy du modèle de boosting est :", accuracy, "\n")

# Calculer la courbe ROC et l'AUC
roc_curve <- suppressMessages(roc(test_labels, xgb_predictions_prob))
auc_value <- auc(roc_curve)
cat("L'AUC du modèle de boosting est :", auc_value, "\n")

# Tracer la courbe ROC
plot(roc_curve, col = "blue", main = "Courbe ROC pour le modèle de boosting")


