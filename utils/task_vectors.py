import torch
from torch.nn.functional import cosine_similarity


class ParameterizedObject():
    def __init__(self, parameter_source):
        """Initialize with a source of parameters (dict or model)."""
        with torch.no_grad():
            if isinstance(parameter_source, dict):
                self.parameters = parameter_source
            else:
                self.parameters = {name: param.clone() for name, param in parameter_source.named_parameters()}
    
    def flatten_parameters(self):
        """Flatten parameters to a single vector."""
        with torch.no_grad():
            param_list = []
            for param in self.parameters.values():
                # Flatten and append the parameter
                param_list.append(param.data.double().view(-1))
            flat_params = torch.cat(param_list)
            return flat_params

    def similarity(self, other):
        """Calculate cosine similarity between two sets of parameters."""
        flat_self = self.flatten_parameters()
        flat_other = other.flatten_parameters()
        flat_self = flat_self.to(flat_other.device)
        print(flat_self.shape)
        print(flat_other.shape)
        min_length = min(flat_self.size(0), flat_other.size(0))
        flat_self_truncated = flat_self[:min_length]
        flat_other_truncated = flat_other[:min_length]

        sim = cosine_similarity(flat_self_truncated.unsqueeze(0), flat_other_truncated.unsqueeze(0))
        return sim.item()

    def l2_norm(self):
        """Calculate the L2 norm of the flattened parameters."""
        with torch.no_grad():
            flat_params = self.flatten_parameters()
            return torch.norm(flat_params, p=2).item()


class TaskVector(ParameterizedObject):
    def __init__(self, pretrained_state_dict=None, finetuned_state_dict=None, vector=None):
        if vector is not None:
            super().__init__(vector)
        else:
            diff_vector = {}
            with torch.no_grad():
                for key in pretrained_state_dict:
                    if pretrained_state_dict[key].dtype in [torch.int64, torch.uint8]:
                        continue
                    diff_vector[key] = finetuned_state_dict[key] - pretrained_state_dict[key]
            super().__init__(diff_vector)

    def __add__(self, other):
        """Add two task vectors together."""
        new_vector = {}
        for key in self.parameters:
            if key not in other.parameters:
                print(f'Warning, key {key} is not present in both task vectors.')
                continue
            new_vector[key] = self.parameters[key] + other.parameters[key]
        return TaskVector(vector=new_vector)
    
    def __radd__(self, other):
        if other is None or isinstance(other, int):
            return self
        return self.__add__(other)

    def __neg__(self):
        """Negate a task vector."""
        new_vector = {key: -param for key, param in self.parameters.items()}
        return TaskVector(vector=new_vector)

    def apply_to(self, pretrained_state_dict, scaling_coef=1.0):
        """Apply a task vector to a pretrained model."""
        new_state_dict = {}
        for key in pretrained_state_dict:
            if key not in self.parameters:
                print(f'Warning: key {key} is present in the pretrained state dict but not in the task vector')
                continue
            new_state_dict[key] = pretrained_state_dict[key] + scaling_coef * self.parameters[key].to(pretrained_state_dict[key].device)
            
        # Optionally, load this state dict to a model
        # model.load_state_dict(new_state_dict, strict=False)
        return new_state_dict


class ModelParameters(ParameterizedObject):
    def __init__(self, model):
        super().__init__(model)


# class TaskVector():
#     def __init__(self, pretrained_state_dict, finetuned_state_dict, vector=None):
#         """Initializes the task vector from a pretrained and a finetuned checkpoints.
        
#         This can either be done by passing two state dicts (one corresponding to the
#         pretrained model, and another to the finetuned model), or by directly passying in
#         the task vector state dict.
#         """
#         if vector is not None:
#             self.vector = vector
#         else:
#             with torch.no_grad():
#                 self.vector = {}
#                 for key in pretrained_state_dict:
#                     if pretrained_state_dict[key].dtype in [torch.int64, torch.uint8]:
#                         continue
#                     self.vector[key] = finetuned_state_dict[key] - pretrained_state_dict[key]
    
#     def __add__(self, other):
#         """Add two task vectors together."""
#         with torch.no_grad():
#             new_vector = {}
#             for key in self.vector:
#                 if key not in other.vector:
#                     print(f'Warning, key {key} is not present in both task vectors.')
#                     continue
#                 new_vector[key] = self.vector[key] + other.vector[key]
#         return TaskVector(vector=new_vector)

#     def __radd__(self, other):
#         if other is None or isinstance(other, int):
#             return self
#         return self.__add__(other)

#     def __neg__(self):
#         """Negate a task vector."""
#         with torch.no_grad():
#             new_vector = {}
#             for key in self.vector:
#                 new_vector[key] = - self.vector[key]
#         return TaskVector(vector=new_vector)

#     def apply_to(self, pretrained_state_dict, scaling_coef=1.0):
#         """Apply a task vector to a pretrained model."""
#         with torch.no_grad():
#             new_state_dict = {}
#             for key in pretrained_state_dict:
#                 if key not in self.vector:
#                     print(f'Warning: key {key} is present in the pretrained state dict but not in the task vector')
#                     continue
#                 new_state_dict[key] = pretrained_state_dict[key] + scaling_coef * self.vector[key]
#         # pretrained_model.load_state_dict(new_state_dict, strict=False)
#         return new_state_dict
    
#     def flatten_parameters(self):
#         """Flatten parameters to a single vector."""
#         with torch.no_grad():
#             param_list = []
#             for key in self.vector:
#                 # Flatten and append the parameter to the list
#                 param_list.append(self.vector[key].double().view(-1))
#             # Concatenate all parameters into a single vector
#             flat_params = torch.cat(param_list)
#             return flat_params

#     def similarity(self, other):
#         """Calculate cosine similarity between two task vectors."""
#         flat_self = self.flatten_parameters()
#         flat_other = other.flatten_parameters()
#         flat_self = flat_self.to(flat_other.device)
#         print(flat_self.unsqueeze(0).shape, flat_other.unsqueeze(0).shape)
#         sim = cosine_similarity(flat_self.unsqueeze(0), flat_other.unsqueeze(0))
#         return sim.item()
    
#     def l2_norm(self):
#         """Calculate the L2 norm of the flattened parameters."""
#         with torch.no_grad():
#             flat_params = self.flatten_parameters()
#             return torch.norm(flat_params, p=2).item()

