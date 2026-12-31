/* Whitelisted aggregate Phase 9 metrics and experimental configurations. No fitted artifacts or corpus. */
window.HINDI_BENCHMARK = {
  "models": [
    {
      "model_id": "ml_knn",
      "name": "K-Nearest Neighbors",
      "family": "traditional_ml",
      "group": "traditional_ml",
      "feature_representation": "word_tfidf_unigram_bigram",
      "feature_dimensions": 30000,
      "validation_macro_f1": 0.8885159251229884,
      "validation_accuracy": 0.8942191890806905,
      "test_macro_f1": 0.8890961636505588,
      "test_accuracy": 0.8924126856684063,
      "test_macro_precision": 0.8952880690445806,
      "test_macro_recall": 0.8870301411320063,
      "test_weighted_f1": 0.8913295572470923,
      "test_roc_auc_ovr_macro": 0.9837100397446864,
      "test_estimated_pipeline_predict_ms_per_article": 3.0008010036360275,
      "training_model_seconds": 0.0931515998672694,
      "training_seconds_basis": "classifier fit only; feature fitting and CV excluded",
      "parameter_count": null,
      "best_epoch": null,
      "test_misclassified": 536,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "n_neighbors": 7,
        "weights": "distance"
      }
    },
    {
      "model_id": "ml_decision_tree",
      "name": "Decision Tree",
      "family": "traditional_ml",
      "group": "traditional_ml",
      "feature_representation": "word_tfidf_unigram_bigram",
      "feature_dimensions": 30000,
      "validation_macro_f1": 0.7657973804844169,
      "validation_accuracy": 0.7641509433962265,
      "test_macro_f1": 0.7510722733531171,
      "test_accuracy": 0.7482938578883982,
      "test_macro_precision": 0.7572673312420327,
      "test_macro_recall": 0.7476220159057007,
      "test_weighted_f1": 0.7521121425476331,
      "test_roc_auc_ovr_macro": 0.8830010536215024,
      "test_estimated_pipeline_predict_ms_per_article": 0.7694355279075625,
      "training_model_seconds": 58.08409080002457,
      "training_seconds_basis": "classifier fit only; feature fitting and CV excluded",
      "parameter_count": null,
      "best_epoch": null,
      "test_misclassified": 1254,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "criterion": "gini",
        "max_depth": 30,
        "min_samples_leaf": 2
      }
    },
    {
      "model_id": "ml_random_forest",
      "name": "Random Forest",
      "family": "traditional_ml",
      "group": "traditional_ml",
      "feature_representation": "word_tfidf_unigram_bigram",
      "feature_dimensions": 30000,
      "validation_macro_f1": 0.8720593507481577,
      "validation_accuracy": 0.8711360899237254,
      "test_macro_f1": 0.8724898541916892,
      "test_accuracy": 0.8713368125250903,
      "test_macro_precision": 0.8788995931998034,
      "test_macro_recall": 0.8702678888503018,
      "test_weighted_f1": 0.870892386888509,
      "test_roc_auc_ovr_macro": 0.9897107327959763,
      "test_estimated_pipeline_predict_ms_per_article": 0.8432175431812547,
      "training_model_seconds": 72.84179450012743,
      "training_seconds_basis": "classifier fit only; feature fitting and CV excluded",
      "parameter_count": null,
      "best_epoch": null,
      "test_misclassified": 641,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "class_weight": null,
        "max_depth": 60,
        "max_features": 0.02,
        "min_samples_leaf": 1,
        "n_estimators": 120
      }
    },
    {
      "model_id": "ml_naive_bayes",
      "name": "Multinomial Naive Bayes",
      "family": "traditional_ml",
      "group": "traditional_ml",
      "feature_representation": "word_tfidf_unigram_bigram",
      "feature_dimensions": 30000,
      "validation_macro_f1": 0.8424875549117288,
      "validation_accuracy": 0.8454435969490165,
      "test_macro_f1": 0.8440195955473101,
      "test_accuracy": 0.8462464873544762,
      "test_macro_precision": 0.843550979714416,
      "test_macro_recall": 0.8535396082324513,
      "test_weighted_f1": 0.8464183845615572,
      "test_roc_auc_ovr_macro": 0.9846436001908909,
      "test_estimated_pipeline_predict_ms_per_article": 0.7704185467831781,
      "training_model_seconds": 0.12844499992206693,
      "training_seconds_basis": "classifier fit only; feature fitting and CV excluded",
      "parameter_count": null,
      "best_epoch": null,
      "test_misclassified": 766,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "alpha": 0.1
      }
    },
    {
      "model_id": "ml_logistic_regression",
      "name": "Logistic Regression",
      "family": "traditional_ml",
      "group": "traditional_ml",
      "feature_representation": "word_tfidf_unigram_bigram",
      "feature_dimensions": 30000,
      "validation_macro_f1": 0.9266051545806078,
      "validation_accuracy": 0.9241268566840626,
      "test_macro_f1": 0.9225019770162614,
      "test_accuracy": 0.9207145724608591,
      "test_macro_precision": 0.9216992620809907,
      "test_macro_recall": 0.9236304910572172,
      "test_weighted_f1": 0.920592297960187,
      "test_roc_auc_ovr_macro": 0.9956077813860282,
      "test_estimated_pipeline_predict_ms_per_article": 0.767641890826192,
      "training_model_seconds": 12.446830899920315,
      "training_seconds_basis": "classifier fit only; feature fitting and CV excluded",
      "parameter_count": null,
      "best_epoch": null,
      "test_misclassified": 395,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "C": 8.0,
        "class_weight": "balanced"
      }
    },
    {
      "model_id": "ml_linear_svm",
      "name": "Linear SVM",
      "family": "traditional_ml",
      "group": "traditional_ml",
      "feature_representation": "word_tfidf_unigram_bigram",
      "feature_dimensions": 30000,
      "validation_macro_f1": 0.9303677819453249,
      "validation_accuracy": 0.9285427539140907,
      "test_macro_f1": 0.9253340812347223,
      "test_accuracy": 0.9241268566840626,
      "test_macro_precision": 0.9256096133459352,
      "test_macro_recall": 0.9254656496544751,
      "test_weighted_f1": 0.923810821166988,
      "test_roc_auc_ovr_macro": 0.9937279561156548,
      "test_estimated_pipeline_predict_ms_per_article": 0.769608932198072,
      "training_model_seconds": 4.782720499904826,
      "training_seconds_basis": "classifier fit only; feature fitting and CV excluded",
      "parameter_count": null,
      "best_epoch": null,
      "test_misclassified": 378,
      "test_rows": 4982,
      "score_kind": "decision_function",
      "parameters": {
        "C": 4.0,
        "class_weight": "balanced"
      }
    },
    {
      "model_id": "dnn_feature_word_tfidf_unigram_bigram__svd_256",
      "name": "DNN · Word TF-IDF",
      "family": "scratch_dnn",
      "group": "representation",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9046199554951488,
      "validation_accuracy": 0.904456041750301,
      "test_macro_f1": 0.898361874361506,
      "test_accuracy": 0.8994379767161782,
      "test_macro_precision": 0.9017772219658078,
      "test_macro_recall": 0.8966555087310696,
      "test_weighted_f1": 0.8984944601126763,
      "test_roc_auc_ovr_macro": 0.99322943590171,
      "test_estimated_pipeline_predict_ms_per_article": 0.8010678040966637,
      "training_model_seconds": 13.588194898562506,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 43595,
      "best_epoch": 50,
      "test_misclassified": 501,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "layer_sizes": [
          256,
          128,
          64,
          32,
          11
        ],
        "activation_name": "relu",
        "initializer": "he",
        "seed": 42,
        "dtype": "float32",
        "input_scale": 16.0
      }
    },
    {
      "model_id": "dnn_feature_char_tfidf_3_5__svd_256",
      "name": "DNN · Character TF-IDF",
      "family": "scratch_dnn",
      "group": "representation",
      "feature_representation": "char_tfidf_3_5__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.8959647385945118,
      "validation_accuracy": 0.897832195905259,
      "test_macro_f1": 0.8870019837992974,
      "test_accuracy": 0.8887996788438378,
      "test_macro_precision": 0.8908807511589242,
      "test_macro_recall": 0.8845137669110605,
      "test_weighted_f1": 0.8882664430283929,
      "test_roc_auc_ovr_macro": 0.9919008485048983,
      "test_estimated_pipeline_predict_ms_per_article": 3.8957259534465223,
      "training_model_seconds": 7.281944300280884,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 43595,
      "best_epoch": 50,
      "test_misclassified": 554,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "layer_sizes": [
          256,
          128,
          64,
          32,
          11
        ],
        "activation_name": "relu",
        "initializer": "he",
        "seed": 42,
        "dtype": "float32",
        "input_scale": 16.0
      }
    },
    {
      "model_id": "dnn_feature_combined_tfidf__svd_256",
      "name": "DNN · Combined TF-IDF",
      "family": "scratch_dnn",
      "group": "representation",
      "feature_representation": "combined_tfidf__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9034739815776699,
      "validation_accuracy": 0.9034524287434765,
      "test_macro_f1": 0.8975479973166798,
      "test_accuracy": 0.8968285828984344,
      "test_macro_precision": 0.8947306047930786,
      "test_macro_recall": 0.9011552335711588,
      "test_weighted_f1": 0.896510563703786,
      "test_roc_auc_ovr_macro": 0.9931215849481091,
      "test_estimated_pipeline_predict_ms_per_article": 4.036444339610334,
      "training_model_seconds": 7.4989815996959805,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 43595,
      "best_epoch": 49,
      "test_misclassified": 514,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "layer_sizes": [
          256,
          128,
          64,
          32,
          11
        ],
        "activation_name": "relu",
        "initializer": "he",
        "seed": 42,
        "dtype": "float32",
        "input_scale": 16.0
      }
    },
    {
      "model_id": "dnn_opt_batch_gd",
      "name": "DNN · Batch GD",
      "family": "scratch_dnn",
      "group": "optimizer",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.3137673157496924,
      "validation_accuracy": 0.34845443596949016,
      "test_macro_f1": 0.3134864942906392,
      "test_accuracy": 0.35547972701726216,
      "test_macro_precision": 0.4569017138684248,
      "test_macro_recall": 0.3305424248461158,
      "test_weighted_f1": 0.3338585448815494,
      "test_roc_auc_ovr_macro": 0.8021042421942259,
      "test_estimated_pipeline_predict_ms_per_article": 0.8005746688401392,
      "training_model_seconds": 6.721687300130725,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 43595,
      "best_epoch": 50,
      "test_misclassified": 3211,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "network": {
          "layer_sizes": [
            256,
            128,
            64,
            32,
            11
          ],
          "activation_name": [
            "relu",
            "relu",
            "relu"
          ],
          "initializer": "he",
          "seed": 42,
          "dtype": "float32",
          "input_scale": 16.0,
          "leaky_alpha": 0.01
        },
        "optimizer": "batch_gd",
        "learning_rate": 0.01,
        "batch_size": 23245,
        "hyperparameters": {}
      }
    },
    {
      "model_id": "dnn_opt_sgd",
      "name": "DNN · Stochastic GD",
      "family": "scratch_dnn",
      "group": "optimizer",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9049004416674044,
      "validation_accuracy": 0.9042553191489362,
      "test_macro_f1": 0.9007088606165109,
      "test_accuracy": 0.900040144520273,
      "test_macro_precision": 0.9006476766072326,
      "test_macro_recall": 0.9012347616246853,
      "test_weighted_f1": 0.8999230778863824,
      "test_roc_auc_ovr_macro": 0.9931851244259993,
      "test_estimated_pipeline_predict_ms_per_article": 0.8000421316939806,
      "training_model_seconds": 433.79540200019255,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 43595,
      "best_epoch": 8,
      "test_misclassified": 498,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "network": {
          "layer_sizes": [
            256,
            128,
            64,
            32,
            11
          ],
          "activation_name": [
            "relu",
            "relu",
            "relu"
          ],
          "initializer": "he",
          "seed": 42,
          "dtype": "float32",
          "input_scale": 16.0,
          "leaky_alpha": 0.01
        },
        "optimizer": "sgd",
        "learning_rate": 0.001,
        "batch_size": 1,
        "hyperparameters": {}
      }
    },
    {
      "model_id": "dnn_opt_mini_batch_gd",
      "name": "DNN · Mini-batch GD",
      "family": "scratch_dnn",
      "group": "optimizer",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9046199554951488,
      "validation_accuracy": 0.904456041750301,
      "test_macro_f1": 0.898361874361506,
      "test_accuracy": 0.8994379767161782,
      "test_macro_precision": 0.9017772219658078,
      "test_macro_recall": 0.8966555087310696,
      "test_weighted_f1": 0.8984944601126763,
      "test_roc_auc_ovr_macro": 0.99322943590171,
      "test_estimated_pipeline_predict_ms_per_article": 0.8001521075800935,
      "training_model_seconds": 13.24514300050214,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 43595,
      "best_epoch": 50,
      "test_misclassified": 501,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "network": {
          "layer_sizes": [
            256,
            128,
            64,
            32,
            11
          ],
          "activation_name": [
            "relu",
            "relu",
            "relu"
          ],
          "initializer": "he",
          "seed": 42,
          "dtype": "float32",
          "input_scale": 16.0,
          "leaky_alpha": 0.01
        },
        "optimizer": "mini_batch_gd",
        "learning_rate": 0.01,
        "batch_size": 128,
        "hyperparameters": {}
      }
    },
    {
      "model_id": "dnn_opt_momentum",
      "name": "DNN · Momentum",
      "family": "scratch_dnn",
      "group": "optimizer",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9032791547343048,
      "validation_accuracy": 0.9020473705339221,
      "test_macro_f1": 0.8996587019494154,
      "test_accuracy": 0.8984343637093537,
      "test_macro_precision": 0.8998740382708053,
      "test_macro_recall": 0.8998494890439376,
      "test_weighted_f1": 0.8979479853833859,
      "test_roc_auc_ovr_macro": 0.9928894939003957,
      "test_estimated_pipeline_predict_ms_per_article": 0.8006017864597659,
      "training_model_seconds": 15.099400599487126,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 43595,
      "best_epoch": 34,
      "test_misclassified": 506,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "network": {
          "layer_sizes": [
            256,
            128,
            64,
            32,
            11
          ],
          "activation_name": [
            "relu",
            "relu",
            "relu"
          ],
          "initializer": "he",
          "seed": 42,
          "dtype": "float32",
          "input_scale": 16.0,
          "leaky_alpha": 0.01
        },
        "optimizer": "momentum",
        "learning_rate": 0.01,
        "batch_size": 128,
        "hyperparameters": {
          "coefficient": 0.9
        }
      }
    },
    {
      "model_id": "dnn_opt_rmsprop",
      "name": "DNN · RMSProp",
      "family": "scratch_dnn",
      "group": "optimizer",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.90754605742667,
      "validation_accuracy": 0.9054596547571256,
      "test_macro_f1": 0.8985963248394913,
      "test_accuracy": 0.8968285828984344,
      "test_macro_precision": 0.8990388594690014,
      "test_macro_recall": 0.8985137360818712,
      "test_weighted_f1": 0.896352519453454,
      "test_roc_auc_ovr_macro": 0.9925076245423,
      "test_estimated_pipeline_predict_ms_per_article": 0.8001413890050327,
      "training_model_seconds": 16.769937600241974,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 43595,
      "best_epoch": 27,
      "test_misclassified": 514,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "network": {
          "layer_sizes": [
            256,
            128,
            64,
            32,
            11
          ],
          "activation_name": [
            "relu",
            "relu",
            "relu"
          ],
          "initializer": "he",
          "seed": 42,
          "dtype": "float32",
          "input_scale": 16.0,
          "leaky_alpha": 0.01
        },
        "optimizer": "rmsprop",
        "learning_rate": 0.001,
        "batch_size": 128,
        "hyperparameters": {
          "rho": 0.9,
          "epsilon": 1e-08
        }
      }
    },
    {
      "model_id": "dnn_opt_adam",
      "name": "DNN · Adam",
      "family": "scratch_dnn",
      "group": "optimizer",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9085726100260914,
      "validation_accuracy": 0.907065435568045,
      "test_macro_f1": 0.9041381934199577,
      "test_accuracy": 0.9026495383380169,
      "test_macro_precision": 0.90439087255671,
      "test_macro_recall": 0.9041332070970379,
      "test_weighted_f1": 0.9024664921642944,
      "test_roc_auc_ovr_macro": 0.9923959440628823,
      "test_estimated_pipeline_predict_ms_per_article": 0.8002461461572403,
      "training_model_seconds": 19.037367700599134,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 43595,
      "best_epoch": 44,
      "test_misclassified": 485,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "network": {
          "layer_sizes": [
            256,
            128,
            64,
            32,
            11
          ],
          "activation_name": [
            "relu",
            "relu",
            "relu"
          ],
          "initializer": "he",
          "seed": 42,
          "dtype": "float32",
          "input_scale": 16.0,
          "leaky_alpha": 0.01
        },
        "optimizer": "adam",
        "learning_rate": 0.001,
        "batch_size": 128,
        "hyperparameters": {
          "beta1": 0.9,
          "beta2": 0.999,
          "epsilon": 1e-08
        }
      }
    },
    {
      "model_id": "dnn_reg_no_regularization",
      "name": "DNN · no regularization",
      "family": "scratch_dnn",
      "group": "regularization",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9155880814542531,
      "validation_accuracy": 0.9142914492171819,
      "test_macro_f1": 0.9098927162964796,
      "test_accuracy": 0.9098755519871538,
      "test_macro_precision": 0.9093460751176196,
      "test_macro_recall": 0.9108424073137225,
      "test_weighted_f1": 0.909501111382509,
      "test_roc_auc_ovr_macro": 0.9942511514181264,
      "test_estimated_pipeline_predict_ms_per_article": 0.8060212164073405,
      "training_model_seconds": 59.397191499592736,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 17163,
      "best_epoch": 63,
      "test_misclassified": 449,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "spec": {
          "hidden": [
            64
          ],
          "activation": "sigmoid",
          "initializer": "xavier",
          "optimizer": "adam",
          "learning_rate": 0.0001,
          "batch_size": 16,
          "hyperparameters": {
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-08
          }
        },
        "regularization": {
          "l1": 0.0,
          "l2": 0.0,
          "dropout": 0.0,
          "early_stopping": false,
          "patience": 10,
          "min_delta": 0.0001
        },
        "epochs_run": 100,
        "reused_from_trial": "epoch_extension"
      }
    },
    {
      "model_id": "dnn_reg_l1_1e-5",
      "name": "DNN · l1 1e-5",
      "family": "scratch_dnn",
      "group": "regularization",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9161044241089642,
      "validation_accuracy": 0.9148936170212766,
      "test_macro_f1": 0.9087516732074491,
      "test_accuracy": 0.9084704937775994,
      "test_macro_precision": 0.9083212714172781,
      "test_macro_recall": 0.909649287824175,
      "test_weighted_f1": 0.908010788733756,
      "test_roc_auc_ovr_macro": 0.9943519561056348,
      "test_estimated_pipeline_predict_ms_per_article": 0.8042796266488417,
      "training_model_seconds": 85.40489119873382,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 17163,
      "best_epoch": 84,
      "test_misclassified": 456,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "spec": {
          "hidden": [
            64
          ],
          "activation": "sigmoid",
          "initializer": "xavier",
          "optimizer": "adam",
          "learning_rate": 0.0001,
          "batch_size": 16,
          "hyperparameters": {
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-08
          }
        },
        "regularization": {
          "l1": 1e-05,
          "l2": 0.0,
          "dropout": 0.0,
          "early_stopping": false,
          "patience": 10,
          "min_delta": 0.0001
        },
        "epochs_run": 100,
        "reused_from_trial": null
      }
    },
    {
      "model_id": "dnn_reg_l1_1e-4",
      "name": "DNN · l1 1e-4",
      "family": "scratch_dnn",
      "group": "regularization",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9127754391339468,
      "validation_accuracy": 0.9112806101967081,
      "test_macro_f1": 0.9041453479677473,
      "test_accuracy": 0.9030509835407466,
      "test_macro_precision": 0.9044390486060911,
      "test_macro_recall": 0.9044340631333605,
      "test_weighted_f1": 0.9026654942280603,
      "test_roc_auc_ovr_macro": 0.9940394908496617,
      "test_estimated_pipeline_predict_ms_per_article": 0.8015332597059982,
      "training_model_seconds": 117.19966480066068,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 17163,
      "best_epoch": 83,
      "test_misclassified": 483,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "spec": {
          "hidden": [
            64
          ],
          "activation": "sigmoid",
          "initializer": "xavier",
          "optimizer": "adam",
          "learning_rate": 0.0001,
          "batch_size": 16,
          "hyperparameters": {
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-08
          }
        },
        "regularization": {
          "l1": 0.0001,
          "l2": 0.0,
          "dropout": 0.0,
          "early_stopping": false,
          "patience": 10,
          "min_delta": 0.0001
        },
        "epochs_run": 100,
        "reused_from_trial": null
      }
    },
    {
      "model_id": "dnn_reg_l2_1e-4",
      "name": "DNN · l2 1e-4",
      "family": "scratch_dnn",
      "group": "regularization",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9161522661583114,
      "validation_accuracy": 0.9150943396226415,
      "test_macro_f1": 0.908374597976474,
      "test_accuracy": 0.9082697711762344,
      "test_macro_precision": 0.9078571112849496,
      "test_macro_recall": 0.909357363625756,
      "test_weighted_f1": 0.9078090026190894,
      "test_roc_auc_ovr_macro": 0.9944117779128302,
      "test_estimated_pipeline_predict_ms_per_article": 0.8012249297303506,
      "training_model_seconds": 94.43505310104229,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 17163,
      "best_epoch": 94,
      "test_misclassified": 457,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "spec": {
          "hidden": [
            64
          ],
          "activation": "sigmoid",
          "initializer": "xavier",
          "optimizer": "adam",
          "learning_rate": 0.0001,
          "batch_size": 16,
          "hyperparameters": {
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-08
          }
        },
        "regularization": {
          "l1": 0.0,
          "l2": 0.0001,
          "dropout": 0.0,
          "early_stopping": false,
          "patience": 10,
          "min_delta": 0.0001
        },
        "epochs_run": 100,
        "reused_from_trial": null
      }
    },
    {
      "model_id": "dnn_reg_l2_1e-3",
      "name": "DNN · l2 1e-3",
      "family": "scratch_dnn",
      "group": "regularization",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9124286042538791,
      "validation_accuracy": 0.9112806101967081,
      "test_macro_f1": 0.9030464623495088,
      "test_accuracy": 0.9018466479325572,
      "test_macro_precision": 0.9038533652753729,
      "test_macro_recall": 0.902930512912929,
      "test_weighted_f1": 0.9014518059602327,
      "test_roc_auc_ovr_macro": 0.9940895557501229,
      "test_estimated_pipeline_predict_ms_per_article": 0.801038117208176,
      "training_model_seconds": 91.44300610013306,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 17163,
      "best_epoch": 98,
      "test_misclassified": 489,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "spec": {
          "hidden": [
            64
          ],
          "activation": "sigmoid",
          "initializer": "xavier",
          "optimizer": "adam",
          "learning_rate": 0.0001,
          "batch_size": 16,
          "hyperparameters": {
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-08
          }
        },
        "regularization": {
          "l1": 0.0,
          "l2": 0.001,
          "dropout": 0.0,
          "early_stopping": false,
          "patience": 10,
          "min_delta": 0.0001
        },
        "epochs_run": 100,
        "reused_from_trial": null
      }
    },
    {
      "model_id": "dnn_reg_dropout_0.10",
      "name": "DNN · dropout 0.10",
      "family": "scratch_dnn",
      "group": "regularization",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9142184153065759,
      "validation_accuracy": 0.9126856684062625,
      "test_macro_f1": 0.901247388238049,
      "test_accuracy": 0.9008430349257326,
      "test_macro_precision": 0.9015422618451322,
      "test_macro_recall": 0.901591483004373,
      "test_weighted_f1": 0.9002883189918236,
      "test_roc_auc_ovr_macro": 0.9937459209380498,
      "test_estimated_pipeline_predict_ms_per_article": 0.8021945001827407,
      "training_model_seconds": 124.83292820095085,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 17163,
      "best_epoch": 31,
      "test_misclassified": 494,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "spec": {
          "hidden": [
            64
          ],
          "activation": "sigmoid",
          "initializer": "xavier",
          "optimizer": "adam",
          "learning_rate": 0.0001,
          "batch_size": 16,
          "hyperparameters": {
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-08
          }
        },
        "regularization": {
          "l1": 0.0,
          "l2": 0.0,
          "dropout": 0.1,
          "early_stopping": false,
          "patience": 10,
          "min_delta": 0.0001
        },
        "epochs_run": 100,
        "reused_from_trial": null
      }
    },
    {
      "model_id": "dnn_reg_dropout_0.25",
      "name": "DNN · dropout 0.25",
      "family": "scratch_dnn",
      "group": "regularization",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.913652427923207,
      "validation_accuracy": 0.9126856684062625,
      "test_macro_f1": 0.9044808797066494,
      "test_accuracy": 0.904656764351666,
      "test_macro_precision": 0.9041678412686895,
      "test_macro_recall": 0.9052414540245427,
      "test_weighted_f1": 0.9042452073797014,
      "test_roc_auc_ovr_macro": 0.9941856569853453,
      "test_estimated_pipeline_predict_ms_per_article": 0.8015706343052887,
      "training_model_seconds": 2587.6479004994035,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 17163,
      "best_epoch": 87,
      "test_misclassified": 475,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "spec": {
          "hidden": [
            64
          ],
          "activation": "sigmoid",
          "initializer": "xavier",
          "optimizer": "adam",
          "learning_rate": 0.0001,
          "batch_size": 16,
          "hyperparameters": {
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-08
          }
        },
        "regularization": {
          "l1": 0.0,
          "l2": 0.0,
          "dropout": 0.25,
          "early_stopping": false,
          "patience": 10,
          "min_delta": 0.0001
        },
        "epochs_run": 100,
        "reused_from_trial": null
      }
    },
    {
      "model_id": "dnn_reg_l2_dropout",
      "name": "DNN · l2 dropout",
      "family": "scratch_dnn",
      "group": "regularization",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9143052225082784,
      "validation_accuracy": 0.9130871136089924,
      "test_macro_f1": 0.90561683674111,
      "test_accuracy": 0.9054596547571256,
      "test_macro_precision": 0.9056333383589376,
      "test_macro_recall": 0.9059468493700806,
      "test_weighted_f1": 0.9051929894859949,
      "test_roc_auc_ovr_macro": 0.9942659854530475,
      "test_estimated_pipeline_predict_ms_per_article": 0.8013206342944075,
      "training_model_seconds": 77.25925169838592,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 17163,
      "best_epoch": 92,
      "test_misclassified": 471,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "spec": {
          "hidden": [
            64
          ],
          "activation": "sigmoid",
          "initializer": "xavier",
          "optimizer": "adam",
          "learning_rate": 0.0001,
          "batch_size": 16,
          "hyperparameters": {
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-08
          }
        },
        "regularization": {
          "l1": 0.0,
          "l2": 0.0001,
          "dropout": 0.25,
          "early_stopping": false,
          "patience": 10,
          "min_delta": 0.0001
        },
        "epochs_run": 100,
        "reused_from_trial": null
      }
    },
    {
      "model_id": "dnn_reg_early_stopping",
      "name": "DNN · early stopping",
      "family": "scratch_dnn",
      "group": "regularization",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9144925526512021,
      "validation_accuracy": 0.9132878362103573,
      "test_macro_f1": 0.9060975817309435,
      "test_accuracy": 0.9060618225612204,
      "test_macro_precision": 0.9063788831859799,
      "test_macro_recall": 0.9061294718647193,
      "test_weighted_f1": 0.9057955848872861,
      "test_roc_auc_ovr_macro": 0.9940956812708158,
      "test_estimated_pipeline_predict_ms_per_article": 0.8030017262208042,
      "training_model_seconds": 33.45900149922818,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 17163,
      "best_epoch": 48,
      "test_misclassified": 468,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "spec": {
          "hidden": [
            64
          ],
          "activation": "sigmoid",
          "initializer": "xavier",
          "optimizer": "adam",
          "learning_rate": 0.0001,
          "batch_size": 16,
          "hyperparameters": {
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-08
          }
        },
        "regularization": {
          "l1": 0.0,
          "l2": 0.0,
          "dropout": 0.0,
          "early_stopping": true,
          "patience": 10,
          "min_delta": 0.0001
        },
        "epochs_run": 58,
        "reused_from_trial": null
      }
    },
    {
      "model_id": "dnn_reg_l2_dropout_early_stopping",
      "name": "DNN · l2 dropout early stopping",
      "family": "scratch_dnn",
      "group": "regularization",
      "feature_representation": "word_tfidf_unigram_bigram__svd_256",
      "feature_dimensions": 256,
      "validation_macro_f1": 0.9102825460200922,
      "validation_accuracy": 0.909273384183059,
      "test_macro_f1": 0.9013544275312797,
      "test_accuracy": 0.9010437575270975,
      "test_macro_precision": 0.9016620794015562,
      "test_macro_recall": 0.9015001151079454,
      "test_weighted_f1": 0.900639395081993,
      "test_roc_auc_ovr_macro": 0.9940202565242768,
      "test_estimated_pipeline_predict_ms_per_article": 0.80263040948058,
      "training_model_seconds": 41.023392100585625,
      "training_seconds_basis": "parameter-update loop across reported budget; feature fit/monitoring/search excluded",
      "parameter_count": 17163,
      "best_epoch": 54,
      "test_misclassified": 493,
      "test_rows": 4982,
      "score_kind": "predict_proba",
      "parameters": {
        "spec": {
          "hidden": [
            64
          ],
          "activation": "sigmoid",
          "initializer": "xavier",
          "optimizer": "adam",
          "learning_rate": 0.0001,
          "batch_size": 16,
          "hyperparameters": {
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-08
          }
        },
        "regularization": {
          "l1": 0.0,
          "l2": 0.0001,
          "dropout": 0.25,
          "early_stopping": true,
          "patience": 10,
          "min_delta": 0.0001
        },
        "epochs_run": 64,
        "reused_from_trial": null
      }
    }
  ],
  "meta": {
    "rows": {
      "train": 23245,
      "val": 4982,
      "test": 4982
    },
    "categories": 11,
    "primary_ml_id": "ml_linear_svm",
    "primary_dnn_id": "dnn_reg_l2_1e-4",
    "selected_id": "ml_linear_svm",
    "candidate_count": 25,
    "policy": "Freeze candidates and validation-selected deployment before parsing test. No fit, refit, calibration, architecture changes or test-driven selection.",
    "paired_bootstrap": {
      "intervals": {
        "accuracy_ml": {
          "lower_95": 0.9170965475712565,
          "upper_95": 0.9315535929345644
        },
        "accuracy_dnn": {
          "lower_95": 0.900040144520273,
          "upper_95": 0.916097952629466
        },
        "accuracy_dnn_minus_ml": {
          "lower_95": -0.022485949417904556,
          "upper_95": -0.009233239662785997
        },
        "macro_f1_ml": {
          "lower_95": 0.9184098187738663,
          "upper_95": 0.9329190761570155
        },
        "macro_f1_dnn": {
          "lower_95": 0.9001250763191403,
          "upper_95": 0.9162095325705828
        },
        "macro_f1_dnn_minus_ml": {
          "lower_95": -0.02393157371991822,
          "upper_95": -0.00998298174932786
        }
      },
      "repeats": 1000,
      "method": "paired stratified percentile bootstrap of fixed predictions"
    },
    "paired_correctness": {
      "both_correct": 4422,
      "ml_only_correct": 182,
      "dnn_only_correct": 103,
      "both_wrong": 275
    }
  }
};
