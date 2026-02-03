import axios from "axios";

const api = axios.create({
  baseURL: "/api",
});

export async function upscaleImage(
  file: File,
  scale: number
): Promise<Blob> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("scale", String(scale));

  const response = await api.post("/upscale", formData, {
    responseType: "blob",
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });

  return response.data;
}

export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  device: string;
}

export async function checkHealth(): Promise<HealthStatus> {
  const response = await api.get("/health");
  return response.data;
}
