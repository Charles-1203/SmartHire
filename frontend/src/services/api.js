
import axios from "axios";

const api = axios.create({
  baseURL: "http://127.0.0.1:8000",
  timeout: 120000,
});

export const analyzeResume = async (file) => {
  const formData = new FormData();
  formData.append("file", file);

  const response = await api.post("/analyze-resume", formData);
  return response.data;
};

export const matchResume = async (file, jobDescription) => {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("job_description", jobDescription);

  const response = await api.post("/hybrid-match", formData);
  return response.data;
};

export default api;
