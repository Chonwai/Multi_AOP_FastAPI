# -*- coding: utf-8 -*-
"""
Core Adapter - 封裝對上游核心算法的調用

這個適配器將 predict/ 目錄中的核心算法封裝為統一的接口。
當 Algorithm Engineer (CaiJianxiu) 更新核心算法時，只需修改此文件。

設計模式：
- Adapter Pattern: 適配上游核心算法
- Facade Pattern: 簡化複雜的核心算法調用
- Singleton Pattern: 全局唯一的適配器實例

維護責任：
- Fullstack Engineer (你) 負責維護此適配器
- Algorithm Engineer (CaiJianxiu) 負責維護 predict/ 目錄
"""

import hashlib
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Any, List, Optional
import torch
from torch_geometric.data import Data

# 添加 predict/ 目錄到 Python 路徑（導入上游核心算法）
PROJECT_ROOT = Path(__file__).parent.parent.parent
PREDICT_DIR = PROJECT_ROOT / "predict"

# 確保 predict/ 目錄存在
if not PREDICT_DIR.exists():
    raise RuntimeError(
        f"Core algorithm directory not found: {PREDICT_DIR}\n"
        "Please ensure the 'predict/' directory exists in the project root."
    )

# 將 predict/ 添加到 Python 路徑（如果尚未添加）
predict_dir_str = str(PREDICT_DIR)
if predict_dir_str not in sys.path:
    sys.path.insert(0, predict_dir_str)

# 導入上游核心算法模塊（不是複製代碼！）
try:
    from aop_def import CombinedModel
    from aop_dataloader import aa_to_int, aa_to_smiles, mol_to_graph
    from seq_model_def import SequenceModel
    from graph_model_def import MPNN
except ImportError as e:
    raise ImportError(
        f"Failed to import core algorithm modules from {PREDICT_DIR}.\n"
        f"Error: {e}\n"
        "Please ensure the 'predict/' directory contains the required modules."
    ) from e

# 修正 xLSTM 在 CPU 環境的後端設定（上游預設為 "cpu"，但 xlstm 僅支援 "vanilla"/"cuda"）
# 單一來源原則：predict/seq_model_def.py 是唯一模型定義來源，
# 此處僅在 adapter 層正規化 backend，不修改上游檔案。
try:
    import seq_model_def as _seq_model_def
    _backend = getattr(_seq_model_def.cfg.slstm_block.slstm, "backend", None)
    if _backend == "cpu":
        _seq_model_def.cfg.slstm_block.slstm.backend = "vanilla"
        print("[CoreAdapter] Normalized xLSTM sLSTM backend: 'cpu' → 'vanilla'")
    elif _backend not in ("vanilla", "cuda", None):
        print(f"[CoreAdapter] WARNING: unexpected xLSTM backend '{_backend}', leaving as-is")
except Exception as e:
    # backend 正規化失敗不應靜默吞掉：記錄後繼續，模型載入時會再報錯
    print(f"[CoreAdapter] WARNING: failed to normalize xLSTM backend: {e}")

# 導入適配器接口
from app.adapters.interfaces import IPredictorCore, IDataProcessor, IModelInfo
from app.adapters.exceptions import (
    ModelAdaptationError,
    DataAdaptationError,
    CoreImportError
)
from app.config import settings
from app.core.data import v2_encoding
from app.utils.exceptions import ValidationError
from app.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Explicit model/encoding contract for one track."""

    version: str
    encoding_version: str
    graph_mode: str
    load_mode: str
    strict_load: bool


def resolve_model_spec(settings_obj: Any = None, version: Optional[str] = None) -> ModelSpec:
    """Resolve the selected track from explicit config, never from file names."""
    configured = settings_obj if settings_obj is not None else settings
    selected = version or getattr(configured, "MODEL_VERSION", "v1")
    if selected == "v1":
        return ModelSpec(
            version="v1",
            encoding_version="v1",
            graph_mode="free_aa",
            load_mode="v1_checkpoint",
            strict_load=False,
        )
    if selected == "v2":
        graph_mode = getattr(configured, "V2_GRAPH_MODE", "free_aa")
        if graph_mode not in v2_encoding.SMILES_MODES:
            raise ModelAdaptationError(
                f"Unsupported V2_GRAPH_MODE: {graph_mode!r}; expected {v2_encoding.SMILES_MODES}"
            )
        return ModelSpec(
            version="v2",
            encoding_version="v2",
            graph_mode=graph_mode,
            load_mode="v2_state_dict",
            strict_load=True,
        )
    raise ModelAdaptationError(f"Unsupported MODEL_VERSION: {selected!r}")


def compute_file_sha256(file_path: str | Path) -> str:
    """Return the lowercase SHA-256 digest of a model file."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CoreAdapter(IPredictorCore, IDataProcessor, IModelInfo):
    """
    核心算法適配器
    
    這個類封裝了對 predict/ 目錄中核心算法的所有調用。
    當上游算法更新時，只需要修改這個類的實現。
    
    職責：
    1. 導入並封裝上游核心算法
    2. 提供統一的接口給 FastAPI 服務層
    3. 處理核心算法的版本差異
    4. 轉換數據格式（如果需要）
    
    使用方式：
        adapter = get_core_adapter()  # 獲取單例
        seq_tensor, graph = adapter.process_sequence("ACDEFGH", 50)
    """
    
    # 支持的氨基酸列表（來自上游算法）
    SUPPORTED_AA = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I',
                    'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']
    
    def __init__(self):
        """初始化適配器"""
        self._model_class = CombinedModel
        self._active_spec: Optional[ModelSpec] = None
        self.last_load_metadata: dict[str, Any] = {}
        logger.info("CoreAdapter initialized successfully")
        logger.info(f"Core algorithm location: {PREDICT_DIR}")

    def get_active_spec(self) -> ModelSpec:
        """Return the spec for the loaded model, or the configured track before load."""
        if self._active_spec is not None:
            return self._active_spec
        return resolve_model_spec(settings)
    
    # ============================================================
    # IPredictorCore 接口實現
    # ============================================================
    
    def load_model(
        self,
        model_path: str,
        device: torch.device,
        model_version: Optional[str] = None,
    ) -> torch.nn.Module:
        """
        加載模型 - 適配上游的模型加載邏輯
        
        這個方法封裝了上游 aop_predict.py 中的模型加載邏輯。
        如果上游的加載方式改變，只需修改這個方法。
        
        Args:
            model_path: 模型文件路徑
            device: 運行設備 (cpu/cuda)
        
        Returns:
            加載好的模型實例
        
        Raises:
            ModelAdaptationError: 模型加載失敗
        """
        try:
            logger.info(f"Loading model from {model_path} on device {device}")
            self.last_load_metadata = {}
            spec = resolve_model_spec(settings, model_version)
            environment = getattr(settings, "ENVIRONMENT", "development")

            if spec.version == "v1":
                expected_sha256 = (
                    (getattr(settings, "MODEL_SHA256", None) or "").strip().lower() or None
                )
                actual_sha256 = compute_file_sha256(model_path)
                if expected_sha256 and actual_sha256 != expected_sha256:
                    raise ModelAdaptationError(
                        f"Model SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}",
                        model_path=model_path,
                    )

                # 創建模型實例
                model = self._model_class()

                # weights_only=False is required: the real checkpoint contains numpy
                # scalars in val_metrics that torch 2.2.2 cannot unpickle safely.
                checkpoint = torch.load(model_path, map_location=device, weights_only=False)

                # 處理不同的 checkpoint 格式（適配上游可能的格式變化）
                if isinstance(checkpoint, dict):
                    if 'model_state_dict' in checkpoint:
                        state_dict = checkpoint['model_state_dict']
                        logger.debug("Loading from checkpoint with 'model_state_dict' key")
                    else:
                        state_dict = checkpoint
                        logger.debug("Loading from checkpoint dictionary")
                else:
                    state_dict = checkpoint
                    logger.debug("Loading from state dict directly")

                # 先剔除形狀不匹配的權重，再讓 load_state_dict 回報缺失/多餘鍵
                model_state = model.state_dict()
                filtered_state = {}
                skipped_keys = []
                for k, v in state_dict.items():
                    if k in model_state and getattr(v, "shape", None) != model_state[k].shape:
                        skipped_keys.append(k)
                    else:
                        filtered_state[k] = v

                incompatible = model.load_state_dict(filtered_state, strict=False)
                missing_keys = list(getattr(incompatible, "missing_keys", []))
                unexpected_keys = list(getattr(incompatible, "unexpected_keys", []))
                self.last_load_metadata = {
                    "model_version": "v1",
                    "model_sha256": actual_sha256,
                    "encoding_version": "v1",
                    "graph_mode": "free_aa",
                    "strict_load": False,
                    "skipped_keys": skipped_keys,
                    "missing_keys": missing_keys,
                    "unexpected_keys": unexpected_keys,
                }

                if skipped_keys or missing_keys or unexpected_keys:
                    logger.warning(
                        "Checkpoint key anomalies: skipped_keys=%s missing_keys=%s unexpected_keys=%s",
                        skipped_keys,
                        missing_keys,
                        unexpected_keys,
                    )

                if environment == "production" and (skipped_keys or missing_keys):
                    logger.error(
                        "Failing closed on incompatible checkpoint in production: "
                        "skipped_keys=%s missing_keys=%s",
                        skipped_keys,
                        missing_keys,
                    )
                    raise ModelAdaptationError(
                        "Model checkpoint is incompatible with the current model architecture "
                        f"in production (skipped_keys={skipped_keys}, missing_keys={missing_keys})",
                        model_path=model_path,
                    )

                # 移動到設備並設置為評估模式
                model.to(device)
                model.eval()
                self._active_spec = spec

                logger.info("Model loaded successfully")
                return model

            expected_sha256 = (
                (getattr(settings, "V2_MODEL_SHA256", None) or "").strip().lower() or None
            )
            if environment == "production" and not expected_sha256:
                raise ModelAdaptationError(
                    "V2_MODEL_SHA256 must be configured for MODEL_VERSION=v2 in production",
                    model_path=model_path,
                )
            actual_sha256 = compute_file_sha256(model_path)
            if expected_sha256 and actual_sha256 != expected_sha256:
                raise ModelAdaptationError(
                    f"Model SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}",
                    model_path=model_path,
                )

            model = self._model_class()
            checkpoint = torch.load(model_path, map_location=device, weights_only=True)
            if not isinstance(checkpoint, dict):
                raise ModelAdaptationError(
                    "v2 artifact must contain a pure state_dict mapping",
                    model_path=model_path,
                )

            state_dict = checkpoint
            model_state = model.state_dict()
            missing_keys = [k for k in model_state if k not in state_dict]
            unexpected_keys = [k for k in state_dict if k not in model_state]
            skipped_keys = [
                k
                for k in model_state
                if k in state_dict
                and getattr(state_dict[k], "shape", None) != model_state[k].shape
            ]
            self.last_load_metadata = {
                "model_version": "v2",
                "model_sha256": actual_sha256,
                "encoding_version": "v2",
                "graph_mode": spec.graph_mode,
                "strict_load": True,
                "skipped_keys": skipped_keys,
                "missing_keys": missing_keys,
                "unexpected_keys": unexpected_keys,
            }
            if skipped_keys or missing_keys or unexpected_keys:
                raise ModelAdaptationError(
                    "Model checkpoint is incompatible with the current model architecture "
                    f"(skipped_keys={skipped_keys}, missing_keys={missing_keys}, "
                    f"unexpected_keys={unexpected_keys})",
                    model_path=model_path,
                )
            try:
                model.load_state_dict(state_dict, strict=True)
            except Exception as load_error:
                raise ModelAdaptationError(
                    f"Strict v2 state_dict load failed: {load_error}",
                    model_path=model_path,
                ) from load_error

            model.to(device)
            model.eval()
            self._active_spec = spec

            logger.info("Model loaded successfully")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise ModelAdaptationError(
                f"Failed to load model from {model_path}: {str(e)}",
                model_path=model_path
            ) from e
    
    def process_sequence(self, sequence: str, seq_length: int) -> Tuple[torch.Tensor, Data]:
        """
        處理序列 - 適配上游的數據處理邏輯
        
        這個方法封裝了上游 aop_dataloader.py 中的數據處理流程：
        1. 序列 → 整數編碼
        2. 序列 → SMILES → 分子圖
        
        Args:
            sequence: 氨基酸序列
            seq_length: 序列最大長度
        
        Returns:
            (序列張量, 圖數據) 元組
        
        Raises:
            ValidationError: 序列無法轉換為有效分子圖（HTTP 422）
            DataAdaptationError: 數據處理失敗
        """
        spec = self.get_active_spec()
        try:
            if spec.version == "v1":
                # 1. 序列轉整數編碼
                seq_int = self.aa_to_int(sequence)

                # 2. 填充或截斷到指定長度
                if len(seq_int) > seq_length:
                    seq_int = seq_int[:seq_length]
                else:
                    seq_int = seq_int + [0] * (seq_length - len(seq_int))

                seq_tensor = torch.tensor(seq_int, dtype=torch.long)

                # 3. 序列轉圖數據
                from rdkit import Chem

                smiles = self.aa_to_smiles(sequence)
                mol = Chem.MolFromSmiles(smiles)

                if mol is None:
                    # 序列無法轉換為有效分子 → 輸入無效，回報 422（而非靜默用空圖預測）
                    msg = f"Sequence cannot be converted to a valid molecule: '{sequence}'"
                    logger.warning(msg)
                    raise ValidationError(
                        f"Invalid sequence: cannot be converted to a valid molecule. "
                        f"Sequence: '{sequence}'",
                        field="sequence"
                    )

                graph = self.mol_to_graph(mol)
                return seq_tensor, graph

            normalized = v2_encoding.normalize_sequence(sequence)
            seq_int = v2_encoding.encode_sequence(
                normalized, seq_length=seq_length, truncate=False
            )
            seq_tensor = torch.tensor(seq_int, dtype=torch.long)
            try:
                graph = v2_encoding.sequence_to_graph(normalized, spec.graph_mode)
            except ValueError as exc:
                msg = f"Sequence cannot be converted to a valid molecule: '{sequence}'"
                logger.warning(msg)
                raise ValidationError(
                    f"Invalid sequence: cannot be converted to a valid molecule. "
                    f"Sequence: '{sequence}'",
                    field="sequence"
                ) from exc
            return seq_tensor, graph
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Failed to process sequence: {str(e)}")
            raise DataAdaptationError(
                f"Failed to process sequence: {str(e)}",
                sequence=sequence
            ) from e
    
    def predict(self,
                model: torch.nn.Module,
                sequences: torch.Tensor,
                x: torch.Tensor,
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                batch: torch.Tensor,
                device: torch.device) -> torch.Tensor:
        """
        執行預測 - 適配上游的前向傳播邏輯
        
        這個方法封裝了上游模型的前向傳播。
        CombinedModel 返回多個輸出，我們只需要最後的預測值。
        
        Args:
            model: 模型實例
            sequences: 序列張量
            x: 節點特徵
            edge_index: 邊索引
            edge_attr: 邊特徵
            batch: 批次索引
            device: 運行設備
        
        Returns:
            預測輸出張量 (概率)
        """
        with torch.inference_mode():
            # 上游模型返回：(seq_features, pooled_seq, graph_features, 
            #               fused_features, last_hidden, outputs)
            # 我們只需要最後的 outputs
            _, _, _, _, _, outputs = model(
                sequences.to(device),
                x.to(device),
                edge_index.to(device),
                edge_attr.to(device),
                batch.to(device)
            )
        return outputs
    
    # ============================================================
    # IDataProcessor 接口實現
    # ============================================================
    
    def aa_to_int(self, sequence: str) -> List[int]:
        """
        直接調用上游的 aa_to_int 函數
        
        這是一個薄封裝，確保即使上游函數簽名改變，
        也只需修改這裡。
        """
        if self.get_active_spec().version == "v2":
            return v2_encoding.aa_to_indices(sequence)
        return aa_to_int(sequence)
    
    def aa_to_smiles(self, sequence: str) -> str:
        """直接調用上游的 aa_to_smiles 函數"""
        spec = self.get_active_spec()
        if spec.version == "v2":
            return v2_encoding.sequence_smiles(sequence, spec.graph_mode)
        return aa_to_smiles(sequence)
    
    def mol_to_graph(self, mol: Any) -> Data:
        """直接調用上游的 mol_to_graph 函數"""
        if self.get_active_spec().version == "v2":
            return v2_encoding.mol_to_graph(mol)
        return mol_to_graph(mol)
    
    # ============================================================
    # IModelInfo 接口實現
    # ============================================================
    
    def get_model_class(self) -> type:
        """獲取模型類（用於高級用途）"""
        return self._model_class
    
    def get_supported_aa(self) -> List[str]:
        """獲取支持的氨基酸列表"""
        return self.SUPPORTED_AA.copy()
    
    # ============================================================
    # 輔助方法
    # ============================================================
    
    def _create_empty_graph(self) -> Data:
        """
        [DEPRECATED] 創建空圖（用於處理無效分子）
        
        ⚠️ 已棄用：從 P0-2 起，無效分子序列會在 process_sequence 直接
        拋出 ValidationError（HTTP 422），不再使用空圖靜默預測。
        此方法僅保留給測試或其他向後相容用途，新程式碼不應呼叫。
        
        Returns:
            空的 PyTorch Geometric Data 對象
        """
        logger.warning(
            "_create_empty_graph() is DEPRECATED. Invalid sequences now raise "
            "ValidationError (HTTP 422) instead of producing empty graphs."
        )
        return Data(
            x=torch.zeros((1, 12), dtype=torch.float),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, 3), dtype=torch.float)
        )
    
    def get_core_version(self) -> str:
        """
        獲取核心算法版本（如果上游提供）
        
        Returns:
            版本字符串，如果無法確定則返回 "unknown"
        """
        # 這是一個預留方法，如果上游提供版本信息，可以在這裡讀取
        return "unknown"


# ============================================================
# Singleton Pattern - 全局適配器實例
# ============================================================

_adapter_instance: Optional[CoreAdapter] = None
_adapter_lock = threading.Lock()


def get_core_adapter() -> CoreAdapter:
    """
    獲取核心適配器單例
    
    使用單例模式確保整個應用只有一個適配器實例。
    線程安全的雙重檢查鎖定。
    
    Returns:
        CoreAdapter 實例
    """
    global _adapter_instance
    
    if _adapter_instance is None:
        with _adapter_lock:
            # 雙重檢查鎖定
            if _adapter_instance is None:
                _adapter_instance = CoreAdapter()
                logger.info("Created singleton CoreAdapter instance")
    
    return _adapter_instance


def reset_adapter() -> None:
    """
    重置適配器單例（主要用於測試）
    
    警告：只應在測試環境中使用
    """
    global _adapter_instance
    with _adapter_lock:
        _adapter_instance = None
        logger.warning("CoreAdapter singleton has been reset")
