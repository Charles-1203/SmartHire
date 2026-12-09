
from resume_predictor import predict_resume

# Four numerical features, matching the training dataset
sample_features = [0.8, 0.7, 0.9, 0.6]

prediction = predict_resume(sample_features)

print("Predicted class:", prediction)
