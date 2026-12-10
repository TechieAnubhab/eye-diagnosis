import torch
import torch.nn as nn
from torchvision import models


MODEL_SPECS = {
    "efficientnet_b0": {
        "builder": models.efficientnet_b0,
        "weights": models.EfficientNet_B0_Weights.DEFAULT,
        "default_img_size": 224,
        "head_attr": "classifier",
    },
    "efficientnet_b2": {
        "builder": models.efficientnet_b2,
        "weights": models.EfficientNet_B2_Weights.DEFAULT,
        "default_img_size": 260,
        "head_attr": "classifier",
    },
    "resnet50": {
        "builder": models.resnet50,
        "weights": models.ResNet50_Weights.DEFAULT,
        "default_img_size": 224,
        "head_attr": "fc",
    },
    "convnext_tiny": {
        "builder": models.convnext_tiny,
        "weights": models.ConvNeXt_Tiny_Weights.DEFAULT,
        "default_img_size": 224,
        "head_attr": "classifier",
    },
    "densenet121": {
        "builder": models.densenet121,
        "weights": models.DenseNet121_Weights.DEFAULT,
        "default_img_size": 224,
        "head_attr": "classifier",
    },
}


def get_supported_models():
    """Return sorted list of supported backbone names."""
    return sorted(MODEL_SPECS.keys())


def get_default_img_size(model_name):
    """Return recommended input image resolution for a supported backbone."""
    key = model_name.lower()
    if key not in MODEL_SPECS:
        raise ValueError(
            f"Unsupported model name '{model_name}'. Choose from: {get_supported_models()}."
        )
    return MODEL_SPECS[key]["default_img_size"]


def _replace_classifier_head(model, model_name, num_classes, dropout_p=0.3):
    key = model_name.lower()
    if key in ("efficientnet_b0", "efficientnet_b2"):
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p, inplace=True),
            nn.Linear(in_features, num_classes),
        )
    elif key == "resnet50":
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
    elif key == "convnext_tiny":
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
    elif key == "densenet121":
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
    return model


def _get_head_module(model, model_name):
    key = model_name.lower()
    if key not in MODEL_SPECS:
        raise ValueError(
            f"Unsupported model name '{model_name}'. Choose from: {get_supported_models()}."
        )
    return getattr(model, MODEL_SPECS[key]["head_attr"])


def _get_backbone_stages(model, model_name):
    """Return ordered list of backbone modules from earliest to deepest."""
    key = model_name.lower()
    if key in ("efficientnet_b0", "efficientnet_b2", "convnext_tiny"):
        return list(model.features.children())
    if key == "resnet50":
        return [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3, model.layer4]
    if key == "densenet121":
        return [
            model.features.conv0,
            model.features.norm0,
            model.features.denseblock1,
            model.features.transition1,
            model.features.denseblock2,
            model.features.transition2,
            model.features.denseblock3,
            model.features.transition3,
            model.features.denseblock4,
            model.features.norm5,
        ]
    raise ValueError(
        f"Unsupported model name '{model_name}'. Choose from: {get_supported_models()}."
    )


def build_model(model_name="efficientnet_b0", num_classes=4, pretrained=True, freeze_base=True, dropout_p=0.3):
    """
    Builds a CNN/vision backbone using Transfer Learning.

    Args:
        model_name (str): Backbone name from get_supported_models()
        num_classes (int): Number of target classes
        pretrained (bool): Whether to load pre-trained ImageNet weights
        freeze_base (bool): Whether to freeze backbone feature extractor layers initially
        dropout_p (float): Dropout probability before final linear classifier
    """
    key = model_name.lower()
    if key not in MODEL_SPECS:
        raise ValueError(
            f"Unsupported model name '{model_name}'. Choose from: {get_supported_models()}."
        )

    spec = MODEL_SPECS[key]
    weights = spec["weights"] if pretrained else None
    model = spec["builder"](weights=weights)

    if freeze_base:
        for param in model.parameters():
            param.requires_grad = False

    _replace_classifier_head(model, key, num_classes=num_classes, dropout_p=dropout_p)
    return model


def unfreeze_backbone(model, model_name="efficientnet_b0", unfreeze_layers_count=2):
    """Freeze entire model, then unfreeze the head and top N backbone stages for Phase 2 fine-tuning."""
    key = model_name.lower()
    if key not in MODEL_SPECS:
        raise ValueError(
            f"Unsupported model name '{model_name}'. Choose from: {get_supported_models()}."
        )

    for param in model.parameters():
        param.requires_grad = False

    head = _get_head_module(model, key)
    for param in head.parameters():
        param.requires_grad = True

    stages = _get_backbone_stages(model, key)
    count = max(0, min(unfreeze_layers_count, len(stages)))
    if count > 0:
        for stage in stages[-count:]:
            for param in stage.parameters():
                param.requires_grad = True

    print(f"[+] Unfrozen top {count} backbone stage(s) for '{key}' fine-tuning!")
    return model


def set_train_mode_preserving_frozen_bn(model):
    """
    Put model in train mode while keeping completely frozen BatchNorm layers in eval mode
    so pretrained running statistics are not corrupted during head-only training.
    """
    model.train()
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            params = list(module.parameters())
            if params and all(not p.requires_grad for p in params):
                module.eval()


def get_parameter_groups(model, model_name, head_lr, backbone_lr):
    """Split trainable parameters into backbone and classifier head groups for differential LR."""
    head = _get_head_module(model, model_name)
    head_param_ids = {id(p) for p in head.parameters()}

    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids]
    head_params = [p for p in head.parameters() if p.requires_grad]

    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    return groups


def get_gradcam_target_layer(model, model_name):
    """Return the final spatial convolutional module for Grad-CAM visualization."""
    key = model_name.lower()
    if key in ("efficientnet_b0", "efficientnet_b2", "convnext_tiny"):
        return model.features[-1]
    if key == "resnet50":
        return model.layer4[-1]
    if key == "densenet121":
        return model.features.denseblock4
    raise ValueError(
        f"Unsupported model name '{model_name}'. Choose from: {get_supported_models()}."
    )


def save_checkpoint(
    filepath,
    model,
    model_name,
    class_names,
    class_to_idx,
    img_size,
    crop_fundus=True,
    epoch=0,
    best_val_loss=None,
    best_val_macro_f1=None,
):
    """Save model weights along with primitive-typed metadata safe for weights_only=True loading."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name": str(model_name),
        "class_names": [str(c) for c in class_names],
        "class_to_idx": {str(k): int(v) for k, v in class_to_idx.items()},
        "img_size": int(img_size),
        "crop_fundus": bool(crop_fundus),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
        "best_val_macro_f1": float(best_val_macro_f1) if best_val_macro_f1 is not None else None,
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(
    filepath,
    device="cpu",
    fallback_model_name="efficientnet_b0",
    fallback_class_names=None,
    fallback_img_size=224,
):
    """
    Load either a metadata-rich checkpoint dict or a legacy raw state_dict checkpoint.
    Returns (model, metadata_dict).
    """
    payload = torch.load(filepath, map_location=device, weights_only=True)

    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        model_name = payload.get("model_name", fallback_model_name)
        class_names = payload.get("class_names", fallback_class_names)
        img_size = int(payload.get("img_size", fallback_img_size))
        crop_fundus = bool(payload.get("crop_fundus", True))
        class_to_idx = payload.get(
            "class_to_idx",
            {name: i for i, name in enumerate(class_names)} if class_names else {},
        )
    else:
        state_dict = payload
        model_name = fallback_model_name
        class_names = fallback_class_names
        img_size = fallback_img_size
        crop_fundus = True
        class_to_idx = {name: i for i, name in enumerate(class_names)} if class_names else {}

    if not class_names:
        raise ValueError(
            "Checkpoint has no 'class_names' metadata; pass fallback_class_names explicitly."
        )

    model = build_model(
        model_name=model_name,
        num_classes=len(class_names),
        pretrained=False,
        freeze_base=False,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    metadata = {
        "model_name": model_name,
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "img_size": img_size,
        "crop_fundus": crop_fundus,
    }
    return model, metadata
