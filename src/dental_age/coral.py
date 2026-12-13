"""Label-free, isolated target stream and two-view FP32 covariance alignment."""
from contextlib import contextmanager
import hashlib

from PIL import Image
import torch
from torch.utils.data import DataLoader

from .cross_site import partitions
from .representation import views
from .style_augmentation import StyleDataset, style_parameters

SCOPE = "cross-site-coral-uda-fold0"
COLUMNS = ["sample_id", "image_path", "group_id"]
UDA = {"method": "coral", "weight": .1, "feature_views": ["global", "local"],
    "feature_dimension": 768, "covariance": "unbiased_n_minus_1_fp32", "view_reduction": "mean",
    "normalization": "squared_frobenius_divided_by_4d_squared", "target_batch_size": 8,
    "target_workers": 0, "target_folds": [1,2,3,4], "target_site": "fkg_ub",
    "target_labels": False, "target_style": True, "target_batchnorm_updates": False,
    "loader_seed_offset": 40000, "cpu_seed_offset": 50000, "cuda_seed_offset": 60000,
    "source_rng_isolated": True, "target_head_forward": False,
    "age_loss": "raw_huber_delta5_divided_by_source_std_squared",
    "coral_loss_scaling": "raw_feature_covariance_no_age_std_rescaling"}


def adaptation_partition(frame):
    train, val, target = partitions(frame, "iium_to_fkg")
    subset = frame.loc[frame.source.eq("fkg_ub") & frame.cv_fold.isin([1,2,3,4])]
    if len(subset) != 308 or len(target) != 75 or not subset.role.eq("development").all():
        raise ValueError("Wrong frozen adaptation population")
    if subset.sample_id.duplicated().any(): raise ValueError("Duplicate adaptation identifiers")
    for other in [train,val,target]:
        if set(subset.group_id)&set(other.group_id) or set(subset.sample_id)&set(other.sample_id):
            raise ValueError("Adaptation/evaluation group leakage")
    # Return a physically separate whitelist: no target labels or age-derived bins.
    return subset[COLUMNS].copy().reset_index(drop=True)


def adaptation_audit(frame, adaptation):
    expected = adaptation_partition(frame)
    if list(adaptation.columns) != COLUMNS or not adaptation.equals(expected):
        raise ValueError("Adaptation is not the frozen label-free whitelist")
    membership = "\n".join("|".join(map(str,row)) for row in adaptation.itertuples(index=False,name=None))
    return {"n":len(adaptation), "groups":int(adaptation.group_id.nunique()), "columns":COLUMNS,
        "membership_sha256":hashlib.sha256(membership.encode()).hexdigest(), "folds":[1,2,3,4], "site":"fkg_ub",
        "all_development":True, "target_labels_passed_to_training":False,
        "disjoint_from_source_train_source_validation_target_evaluation":True,
        "target_evaluation_n":75, "historical_age_stratified_split":True, "holdout_evaluated":False}


class UnlabeledStyleDataset(StyleDataset):
    def __init__(self, frame, root, config, epoch):
        if list(frame.columns) != COLUMNS or frame.empty or frame.sample_id.duplicated().any():
            raise ValueError("Target dataset accepts only sample_id,image_path,group_id")
        super().__init__(frame,root,"dualview_320",True,config["image"]["style"],config["seed"],epoch)

    def __getitem__(self,index):
        row = self.frame.iloc[index]
        path = (self.root/row.image_path).resolve()
        if not path.is_relative_to(self.root.resolve()): raise ValueError("Image left the project dataset root")
        with Image.open(path) as image: prepared = views(image,self.variant)
        self.tail.parameters = style_parameters(row.sample_id,self.epoch,self.seed,self.settings)
        before = torch.get_rng_state()
        first = self.tail(prepared[0])
        after = torch.get_rng_state()
        torch.set_rng_state(before)
        second = self.tail(prepared[1])
        torch.set_rng_state(after)
        return {"image":torch.stack([first,second]), "sample_id":row.sample_id}


def covariance_loss(source,target):
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1] or min(len(source),len(target)) < 2:
        raise ValueError("CORAL needs two finite matrices with n>=2 and matched feature dimensions")
    with torch.autocast(device_type=source.device.type,enabled=False):
        a,b = source.float(),target.float()
        a,b = a-a.mean(0),b-b.mean(0)
        ca,cb = a.T@a/(len(a)-1), b.T@b/(len(b)-1)
        return (ca-cb).square().sum()/(4*source.shape[1]**2)


def require_stateless_backbone(model):
    if any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in model.modules()):
        raise ValueError("A BN-exposed target stream requires a new matched control")
    if list(model.backbone.named_buffers()): raise ValueError("Mutable backbone buffers require a separate audit")


@contextmanager
def features_from_source(model):
    features=[]
    handle=model.backbone.register_forward_hook(lambda module,args,output:features.append(output))
    try: yield features
    finally: handle.remove()


class TargetStream:
    """Independent loader, augmentation and CUDA streams; source randomness is unchanged."""
    def __init__(self, config, frame, root, epoch, device):
        seed=config["seed"]
        self.device=torch.device(device)
        self.cpu_state=torch.Generator().manual_seed(seed+UDA["cpu_seed_offset"]+epoch).get_state()
        self.cuda_state=(torch.Generator(device=self.device).manual_seed(seed+UDA["cuda_seed_offset"]+epoch).get_state()
                         if self.device.type=="cuda" else None)
        self.generator=torch.Generator().manual_seed(seed+UDA["loader_seed_offset"]+epoch)
        self.loader=DataLoader(UnlabeledStyleDataset(frame,root,config,epoch),batch_size=8,shuffle=True,
            num_workers=0,pin_memory=self.device.type=="cuda",generator=self.generator,drop_last=False)
        self.iterator=None
        self.cycles=0
        self.exposures=0
        self.ids=set()

    @contextmanager
    def isolated(self, cuda=False):
        devices=[self.device.index] if cuda and self.device.type=="cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.cpu_state)
            if devices: torch.cuda.set_rng_state(self.cuda_state,self.device)
            try: yield
            finally:
                self.cpu_state=torch.get_rng_state()
                if devices: self.cuda_state=torch.cuda.get_rng_state(self.device)

    def next(self):
        with self.isolated():
            if self.iterator is None: self.iterator=iter(self.loader)
            try: batch=next(self.iterator)
            except StopIteration:
                self.cycles+=1
                self.iterator=iter(self.loader)
                batch=next(self.iterator)
        self.exposures+=len(batch["sample_id"])
        self.ids.update(batch["sample_id"])
        return batch

    def forward(self,model,images):
        with self.isolated(cuda=True): return [model.backbone(images[:,i]) for i in range(2)]

    def state_dict(self):
        return {"cpu_rng":self.cpu_state,"cuda_rng":self.cuda_state,"loader_rng":self.generator.get_state(),
            "cycles":self.cycles,"exposures":self.exposures,"unique_ids":sorted(self.ids)}


def coral_objective(model, images, ages, target_images, stream, criterion, weight=.1):
    require_stateless_backbone(model)
    with features_from_source(model) as source: predictions=model(images)
    if len(source)!=2: raise ValueError("Expected exactly two original source backbone calls")
    age_loss=criterion(predictions,ages)
    if weight==0:
        # Exercise the extra path while preserving the original loss/gradients exactly.
        with torch.no_grad(): stream.forward(model,target_images)
        zero=age_loss.detach()*0
        return age_loss, (age_loss,zero,zero,zero)
    target=stream.forward(model,target_images)
    global_loss,local_loss=[covariance_loss(a,b) for a,b in zip(source,target)]
    coral=(global_loss+local_loss)/2
    return age_loss+weight*coral,(age_loss,global_loss,local_loss,coral)
