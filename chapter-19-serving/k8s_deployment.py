"""
Kubernetes Deployment for LLM Serving (vLLM/TGI/TensorRT-LLM)
"""

# ---------------------------------------------------------
# VLLM DEPLOYMENT (YAML como string para referência)
# ---------------------------------------------------------
vllm_deployment_yaml = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-llama-70b
  namespace: llm-serving
spec:
  replicas: 3
  selector:
    matchLabels:
      app: vllm-llama-70b
  template:
    metadata:
      labels:
        app: vllm-llama-70b
    spec:
      containers:
      - name: vllm
        image: vllm/vllm-openai:latest
        command:
          - python
          - -m
          - vllm.entrypoints.openai.api_server
          - --model=/models/llama-3-70b-awq
          - --tensor-parallel-size=4
          - --gpu-memory-utilization=0.95
          - --max-model-len=8192
          - --max-num-batched-tokens=8192
          - --max-num-seqs=256
          - --enable-prefix-caching
          - --enable-chunked-prefill
          - --quantization=awq
          - --host=0.0.0.0
          - --port=8000
        ports:
        - containerPort: 8000
        resources:
          requests:
            nvidia.com/gpu: 4
            memory: "120Gi"
            cpu: "32"
          limits:
            nvidia.com/gpu: 4
            memory: "140Gi"
            cpu: "48"
        volumeMounts:
        - name: models
          mountPath: /models
        - name: shm
          mountPath: /dev/shm
        env:
        - name: CUDA_VISIBLE_DEVICES
          value: "0,1,2,3"
        - name: PYTORCH_CUDA_ALLOC_CONF
          value: "expandable_segments:True"
        - name: VLLM_API_KEY
          valueFrom:
            secretKeyRef:
              name: vllm-api-key
              key: api-key
      volumes:
      - name: models
        persistentVolumeClaim:
          claimName: models-pvc
      - name: shm
        emptyDir:
          medium: Memory
          sizeLimit: 32Gi
"""

# ---------------------------------------------------------
# SERVICE
# ---------------------------------------------------------
vllm_service_yaml = """apiVersion: v1
kind: Service
metadata:
  name: vllm-llama-70b
  namespace: llm-serving
spec:
  type: ClusterIP
  ports:
  - port: 8000
    targetPort: 8000
  selector:
    app: vllm-llama-70b
"""

# ---------------------------------------------------------
# HPA (Horizontal Pod Autoscaler)
# ---------------------------------------------------------
vllm_hpa_yaml = """apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: vllm-llama-70b-hpa
  namespace: llm-serving
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: vllm-llama-70b
  minReplicas: 2
  maxReplicas: 20
  metrics:
  - type: Resource
    resource:
      name: nvidia.com/gpu
      target:
        type: Utilization
        averageUtilization: 80
  behavior:
    scaleDown:
      stabilizationWindowSeconds: 300
      policies:
      - type: Percent
        value: 10
        periodSeconds: 60
    scaleUp:
      stabilizationWindowSeconds: 60
      policies:
      - type: Percent
        value: 50
        periodSeconds: 30
      - type: Pods
        value: 2
        periodSeconds: 30
      selectPolicy: Max
"""

# ---------------------------------------------------------
# PROMETHEUS SERVICE MONITOR
# ---------------------------------------------------------
servicemonitor_yaml = """apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: vllm-monitor
  namespace: llm-serving
spec:
  selector:
    matchLabels:
      app: vllm-llama-70b
  endpoints:
  - port: 8000
    path: /metrics
    interval: 15s
"""


class KubernetesDeployer:
    """
    Helper para deploy de servidores LLM no Kubernetes
    """

    def __init__(self, namespace: str = "llm-serving"):
        self.namespace = namespace

    def create_deployment_yaml(self, model_path: str, tp_size: int = 4) -> str:
        """
        Gera o YAML de deployment do vLLM
        """
        return vllm_deployment_yaml.replace(
            "/models/llama-3-70b-awq", model_path
        ).replace(
            "--tensor-parallel-size=4", f"--tensor-parallel-size={tp_size}"
        )

    def create_hpa_yaml(self, min_replicas: int = 2, max_replicas: int = 20) -> str:
        """
        Gera o YAML do HPA
        """
        return vllm_hpa_yaml.replace(
            "minReplicas: 2", f"minReplicas: {min_replicas}"
        ).replace(
            "maxReplicas: 20", f"maxReplicas: {max_replicas}"
        )
