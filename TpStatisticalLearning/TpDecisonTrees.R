# Nettoyer l'environnement
rm(list = ls())
# Charger les bibliothèques nécessaires
library(ggplot2)
library(rpart)        
library(caret)        
library(rpart.plot)  
library(pROC)

#charger les données car evaluation
tryCatch({
  df <- read.csv("6 car_evaluation.csv", sep = ";", stringsAsFactors = TRUE)
}, error = function(e) {
  message("Erreur:Impossible d'importer le fichier CSV. Veuillez vérifier s'il existe et s'il se trouve au bon emplacement.")
  stop(e)
})

# Afficher les premières lignes de la base de données
head(df)

# Typologie des variables
str(df)

# Vérification des valeurs manquantes
sum(is.na(df))

# Résumé statistique des variables
summary(df)

# Distribution des variables catégorielles avec un tableau de fréquence
table(df$buying)
table(df$maint)
table(df$doors)
table(df$persons)
table(df$lug_boot)
table(df$safety)
table(df$class)

# Visualisation des distributions avec des graphiques à barres
ggplot(df, aes(x = buying)) +
  geom_bar(fill = "gray") +
  theme_minimal() +
  ggtitle("Distribution de la variable 'buying'")

ggplot(df, aes(x = class)) +
  geom_bar(fill = "gray") +
  theme_minimal() +
  ggtitle("Distribution de la variable 'class'")

# Comme il s'agit ici de variables catégoriques, les boxplots ne sont pas adaptés.
# Pour cet ensemble de données, il est plus logique d'utiliser des diagrammes en barres.

# Séparation des données en ensemble d'entraînement et de test (70% entraînement, 30% test)
set.seed(123)  # Pour rendre les résultats reproductibles
trainIndex <- createDataPartition(df$class, p = 0.7, list = FALSE)
trainData <- df[trainIndex, ]
testData <- df[-trainIndex, ]
prop.table(table(trainData$class))
prop.table(table(testData$class))

# Créer un modèle d’arbre de décision
arbre_modele <- rpart(class ~ ., data = trainData, method = "class")
# Afficher un résumé de l'arbre
summary(arbre_modele)
# Visualiser l'arbre
rpart.plot(arbre_modele)
# expliciter puis tracer les valeurs de l'erreur par validation croisée en fonction de cp
printcp(arbre_modele)
plotcp(arbre_modele)
#obtention d'un cp optimisé après élagage:
cp_table <- arbre_modele$cptable
min_xerror <- min(cp_table[, "xerror"])
min_xerror
min_xerror_row <- cp_table[which.min(cp_table[, "xerror"]), ]
best_cp <- min_xerror_row["CP"]
best_cp
#Construction de l'arbre avec le cp optimisé:
arbre_best_cp <- rpart(class ~ ., data = trainData, method = "class",
                       control = rpart.control(cp = best_cp))
rpart.plot(arbre_best_cp)
printcp(arbre_best_cp)
plotcp(arbre_best_cp)
summary(arbre_best_cp)

# Optimisation par validation croisée à la main: 
# Diviser les données d'entraînement en 10 échantillons
folds <- createFolds(trainData$class, k = 10, list = TRUE, returnTrain = TRUE)

# Stocker les erreurs pour chaque CP
cp_values <- seq(0.01, 0.1, by = 0.001)  
errors_per_cp <- numeric(length(cp_values))  

for (cp_idx in seq_along(cp_values)) {
  current_cp <- cp_values[cp_idx]
  total_error <- 0
  
  # Validation croisée à 10 folds
  for (i in seq_along(folds)) {
    # Créer les ensembles d'entraînement et de validation
    train_fold <- trainData[folds[[i]], ]
    validation_fold <- trainData[-folds[[i]], ]
    
    # Entraîner l'arbre de décision sur le fold d'entraînement
    arbre_cv <- rpart(class ~ ., data = train_fold, method = "class", 
                      control = rpart.control(cp = current_cp))
    
    # Faire des prédictions sur le fold de validation
    predictions <- predict(arbre_cv, validation_fold, type = "class")
    
    # Calculer l'erreur pour ce fold
    fold_error <- mean(predictions != validation_fold$class)  
    total_error <- total_error + fold_error  
  }
  
  # Calculer l'erreur moyenne sur les 10 folds pour ce CP
  errors_per_cp[cp_idx] <- total_error / 10
}

# 3. Trouver le CP avec l'erreur moyenne la plus faible
best_cp_idx <- which.min(errors_per_cp)
best_cp <- cp_values[best_cp_idx]

# Afficher le CP optimal et l'erreur correspondante
cat("Le CP optimal est :", best_cp, "\n")
cat("L'erreur minimale correspondante est :", errors_per_cp[best_cp_idx], "\n")

# Validation croisée en utilisant la fonction train:
# Définir la méthode de validation croisée à 10 folds
train_control <- trainControl(method = "cv", number = 10)
arbre_opt <- train(class ~ ., data = trainData, 
               method = "rpart",  
               trControl = train_control,  
               tuneGrid = data.frame(cp = seq(0.02, 0.1, length.out = 100))) 
print(arbre_opt)
plot(arbre_opt)
rpart.plot(arbre_opt$finalModel)

# Faire des prédictions sur l'ensemble de test
arbre_predictions <- predict(arbre_best_cp, newdata = testData, type = "class")
# Calculer l'accuracy globale
accuracy <- mean(arbre_predictions == testData$class)
cat("L'accuracy globale est :", accuracy, "\n")

# Prédiction avec matrice de confusion:
conf_matrix <- confusionMatrix(arbre_predictions, testData$class)
print(conf_matrix$table)
erreur_classification <- 1 - sum(diag(conf_matrix$table)) / sum(conf_matrix$table)
# Afficher des métriques supplémentaires
cat("Précision, Rappel et F1-Score par classe:\n")
print(conf_matrix$byClass)

#Courbe ROC et AUC:
probs <- predict(arbre_best_cp, newdata = testData, type = "prob")
roc_curve <- suppressMessages(roc(testData$class, probs[, "acc"]))
# Tracer la courbe ROC
plot(roc_curve, col = "blue", main = "Courbe ROC pour le modèle optimal")
# Afficher l'AUC
auc_value <- auc(roc_curve)
cat("L'AUC pour la classe 'acc' est :", auc_value, "\n")

