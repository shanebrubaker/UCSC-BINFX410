"""Teach the simulator's CloudFormation about Aurora clusters and secrets.

Moto can create both, but its CloudFormation cannot, and the template in
C08/exercise-cloudformation needs it to. aws_local.py loads this file; you do
not need to run it.
"""
from moto.cloudformation import parsing
from moto.cloudformation.models import CloudFormationBackend
from moto.ec2.models import ec2_backends
from moto.ec2.models.route_tables import RouteTable
from moto.rds.models import DBInstance, rds_backends
from moto.secretsmanager.models import secretsmanager_backends


def _snake(name):
    out = "".join("_" + c.lower() if c.isupper() else c for c in name)
    return out.lstrip("_").replace("d_b_", "db_")


class _AuroraCluster:
    ATTRIBUTES = {
        "Endpoint.Address": "endpoint",
        "Endpoint.Port": "port",
        "ReadEndpoint.Address": "reader_endpoint",
        "DBClusterArn": "db_cluster_arn",
    }
    # Settings that AWS changes without replacing the cluster
    UPDATABLE = [
        "BackupRetentionPeriod",
        "PreferredBackupWindow",
        "PreferredMaintenanceWindow",
    ]

    def __init__(self, cluster):
        self.cluster = cluster

    @staticmethod
    def cloudformation_name_type():
        return "DBClusterIdentifier"

    @staticmethod
    def cloudformation_type():
        return "AWS::RDS::DBCluster"

    @classmethod
    def has_cfn_attr(cls, attr):
        # Moto may pass just the first part, such as "Endpoint"
        return any(a == attr or a.startswith(attr + ".") for a in cls.ATTRIBUTES)

    @property
    def physical_resource_id(self):
        return self.cluster.db_cluster_identifier

    def is_created(self):
        return True

    def get_cfn_attribute(self, name):
        return getattr(self.cluster, self.ATTRIBUTES[name])

    @classmethod
    def create_from_cloudformation_json(
        cls, resource_name, cloudformation_json, account_id, region_name, **kwargs
    ):
        props = dict(cloudformation_json["Properties"])
        props["DBClusterIdentifier"] = resource_name.lower()
        settings = {_snake(k): v for k, v in props.items()}
        settings["serverless_v2_scaling_configuration"] = cls._scaling(props)
        # A reference to a subnet group arrives as an object, not a name
        group = props.get("DBSubnetGroupName")
        settings["db_subnet_group_name"] = getattr(group, "name", group)
        settings["port"] = int(props.get("Port", 5432))
        backend = rds_backends[account_id][region_name]
        return cls(backend.create_db_cluster(settings))

    @staticmethod
    def _scaling(props):
        scaling = props.get("ServerlessV2ScalingConfiguration")
        return {_snake(k): float(v) for k, v in scaling.items()} if scaling else None

    @classmethod
    def update_from_cloudformation_json(
        cls, original_resource, new_resource_name, cloudformation_json, account_id, region_name
    ):
        props = cloudformation_json["Properties"]
        cluster = original_resource.cluster
        for name in cls.UPDATABLE:
            if name in props:
                setattr(cluster, _snake(name), props[name])
        cluster.serverless_v2_scaling_configuration = cls._scaling(props)
        return original_resource

    def delete(self, account_id, region_name):
        rds_backends[account_id][region_name].delete_db_cluster(self.physical_resource_id)


class _Secret:
    def __init__(self, arn):
        self.arn = arn

    @staticmethod
    def cloudformation_name_type():
        return "Name"

    @staticmethod
    def cloudformation_type():
        return "AWS::SecretsManager::Secret"

    @classmethod
    def has_cfn_attr(cls, attr):
        return attr == "Id"

    @property
    def physical_resource_id(self):
        return self.arn

    def is_created(self):
        return True

    def get_cfn_attribute(self, name):
        return self.arn

    @classmethod
    def create_from_cloudformation_json(
        cls, resource_name, cloudformation_json, account_id, region_name, **kwargs
    ):
        props = cloudformation_json["Properties"]
        backend = secretsmanager_backends[account_id][region_name]
        backend.create_secret(
            name=resource_name,
            secret_string=props.get("SecretString"),
            secret_binary=None,
            description=props.get("Description"),
            tags=props.get("Tags"),
            kms_key_id=props.get("KmsKeyId"),
            client_request_token=None,
            replica_regions=[],
            force_overwrite=False,
        )
        return cls(backend.describe_secret(resource_name).arn)

    @classmethod
    def update_from_cloudformation_json(
        cls, original_resource, new_resource_name, cloudformation_json, account_id, region_name
    ):
        original_resource.delete(account_id, region_name)
        return cls.create_from_cloudformation_json(
            new_resource_name, cloudformation_json, account_id, region_name
        )

    def delete(self, account_id, region_name):
        secretsmanager_backends[account_id][region_name].delete_secret(
            self.arn, recovery_window_in_days=None, force_delete_without_recovery=True
        )


def _create_instance(
    cls, resource_name, cloudformation_json, account_id, region_name, **kwargs
):
    """Like Moto's version, but an instance in a cluster really joins it."""
    props = cloudformation_json["Properties"]
    if "DBClusterIdentifier" not in props:
        return _original_create_instance(
            resource_name, cloudformation_json, account_id, region_name, **kwargs
        )
    settings = {_snake(k): v for k, v in props.items()}
    settings["db_instance_identifier"] = resource_name.lower()
    return rds_backends[account_id][region_name].create_db_instance(settings)


def _clean_json(resource_json, resources_map):
    """Keep all of ${Cluster.Endpoint.Port}. Moto drops everything after Endpoint."""
    if isinstance(resource_json, dict):
        parts = resource_json.get("Fn::GetAtt")
        if isinstance(parts, list) and len(parts) > 2:
            resource_json = {"Fn::GetAtt": [parts[0], ".".join(parts[1:])]}
    return _original_clean_json(resource_json, resources_map)


def _delete_route_table(self, account_id, region_name):
    """Moto leaves the stack's route table behind, which blocks deleting the VPC."""
    ec2_backends[account_id][region_name].delete_route_table(self.id)


def _validate_template(self, template):
    """Reject only errors. Moto also rejects style warnings; AWS does not."""
    return [m for m in _original_validate(self, template) if m.rule.id.startswith("E")]


_original_create_instance = DBInstance.create_from_cloudformation_json
_original_clean_json = parsing.clean_json
_original_validate = CloudFormationBackend.validate_template


def install():
    """Add the missing types to Moto's lookup tables."""
    models = parsing.get_model_map()
    for model in (_AuroraCluster, _Secret):
        kind = model.cloudformation_type()
        if kind not in models:
            models[kind] = model
            parsing.get_model_list().append(model)
            parsing.get_name_type_map()[kind] = model.cloudformation_name_type()
    DBInstance.create_from_cloudformation_json = classmethod(_create_instance)
    CloudFormationBackend.validate_template = _validate_template
    parsing.clean_json = _clean_json
    RouteTable.delete = _delete_route_table
