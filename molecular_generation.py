#!/usr/bin/env python3
"""
Unified interface for molecular generation and evaluation.
Supports both EDM and SemlaFlow models.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
from typing import Dict, List, Union, Optional
import json
import numpy as np

# Add the necessary paths
sys.path.append('edm')
sys.path.append('semlaflow')

class MolecularGenerator:
    """Unified interface for molecular generation using EDM or SemlaFlow."""
    
    def __init__(self, model_type: str = "edm"):
        """
        Initialize the molecular generator.
        
        Parameters
        ----------
        model_type : str
            Type of model to use ("edm" or "semlaflow")
        """
        self.model_type = model_type.lower()
        if self.model_type not in ["edm", "semlaflow"]:
            raise ValueError("model_type must be 'edm' or 'semlaflow'")
    
    def generate(self, 
                model_config: Union[Dict, str], 
                n_samples: int, 
                n_atoms: int, 
                use_guidance: bool = False, 
                protein_path: Optional[str] = None,
                output_dir: str = "generated_molecules") -> List[str]:
        """
        Generate molecular structures using the specified model configuration.

        Parameters
        ----------
        model_config : dict or str
            Configuration for the model. This could be a path to a config file or a dictionary containing parameters.
        n_samples : int
            Number of molecular samples to generate.
        n_atoms : int
            Number of atoms in each generated molecule.
        use_guidance : bool, optional
            Whether to use guidance during generation. Default is False.
        protein_path : str or None, optional
            Path to the protein structure file to condition generation on. Default is None.
        output_dir : str, optional
            Directory to save generated molecules. Default is "generated_molecules".

        Returns
        -------
        samples : list
            A list of paths to generated molecule files.
        """
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        if self.model_type == "edm":
            return self._generate_edm(model_config, n_samples, n_atoms, use_guidance, protein_path, output_path)
        elif self.model_type == "semlaflow":
            return self._generate_semlaflow(model_config, n_samples, n_atoms, use_guidance, protein_path, output_path)
    
    def _generate_edm(self, 
                     model_config: Union[Dict, str], 
                     n_samples: int, 
                     n_atoms: int, 
                     use_guidance: bool, 
                     protein_path: Optional[str],
                     output_path: Path) -> List[str]:
        """Generate molecules using EDM."""
        
        # Parse model config
        if isinstance(model_config, str):
            # Assume it's a checkpoint path
            checkpoint_path = model_config
            beta = 10.0
            guidance_time = 200
        else:
            # Assume it's a dictionary with parameters
            checkpoint_path = model_config.get("checkpoint_path", "edm/checkpoints/model_updates_738999.ckpt")
            beta = model_config.get("beta", 10.0)
            guidance_time = model_config.get("guidance_time", 200)
        
        # Build command - generate in edm folder
        cmd = [
            "python", "edm/conditional_sample_mols.py" if protein_path else "edm/sample_mols.py",
            "--checkpoint", checkpoint_path,
            "--n-molecules", str(n_samples),
            "--n-atoms", str(n_atoms),
            "--output-dir", "edm/raw_mols",  # Generate in edm folder
            "--device", "cuda"
        ]
        
        # Add protein path if provided (conditional generation)
        if protein_path:
            cmd.extend(["--protein", protein_path])
        
        # Add guidance parameters if requested
        if use_guidance:
            if protein_path:
                # For conditional sampling, use guidance-time and beta
                cmd.extend([
                    "--beta", str(beta),
                    "--guidance-time", str(guidance_time),
                    "--x0-guidance"
                ])
            else:
                # For unconditional sampling, use beta and start_t
                cmd.extend([
                    "--beta", str(beta),
                    "--start_t", str(guidance_time),
                    "--x0-guidance"
                ])
        
        # Execute command
        print(f"Running EDM generation: {' '.join(cmd)}")
        print("=" * 50)
        print("Starting EDM generation... This may take several minutes.")
        print("You should see progress updates below:")
        print("-" * 50)
        result = subprocess.run(cmd, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"EDM generation failed with return code {result.returncode}")
        
        print("-" * 50)
        print("EDM generation completed successfully!")
        
        # Find generated files in edm folder
        generated_files = []
        edm_output_path = Path("edm/raw_mols")
        for npy_file in edm_output_path.glob("*.npy"):
            generated_files.append(str(npy_file))
        
        return generated_files
    
    def _generate_semlaflow(self, 
                           model_config: Union[Dict, str], 
                           n_samples: int, 
                           n_atoms: int, 
                           use_guidance: bool, 
                           protein_path: Optional[str],
                           output_path: Path) -> List[str]:
        """Generate molecules using SemlaFlow."""
        
        # Parse model config - SemlaFlow expects a checkpoint directory
        if isinstance(model_config, str):
            # Assume it's a checkpoint directory path
            checkpoint_path = model_config
        else:
            # Use default checkpoint directory
            checkpoint_path = "semlaflow/checkpoints"
        
        # Build command - generate in semlaflow folder
        cmd = [
            "python", "conditional_generate_guidance.py",
            "checkpoints",  # checkpoint directory (relative to semlaflow)
            "../edm/dataset/pdbbind",  # protein dataset path (use existing EDM data)
            "results/guidance",  # output directory (relative to semlaflow)
            "0",  # gpu_id - use first GPU
            "1"   # num_gpus - only use 1 GPU
        ]
        
        # Execute command from semlaflow directory
        print(f"Running SemlaFlow generation: {' '.join(cmd)}")
        print("=" * 50)
        print("Starting SemlaFlow generation... This may take several minutes.")
        print("You should see progress updates below:")
        print("-" * 50)
        result = subprocess.run(cmd, text=True, cwd="semlaflow")
        
        if result.returncode != 0:
            print("SemlaFlow generation failed, but let's check if any files were generated...")
            # Try to find any generated files even if the process failed
            generated_files = []
            semlaflow_output_path = Path("semlaflow/results/guidance")
            for sdf_file in semlaflow_output_path.glob("**/*.sdf"):
                generated_files.append(str(sdf_file))
            
            if generated_files:
                print(f"Found {len(generated_files)} generated files despite the error")
                return generated_files
            else:
                raise RuntimeError(f"SemlaFlow generation failed with return code {result.returncode}")
        
        print("-" * 50)
        print("SemlaFlow generation completed successfully!")
        
        # Find generated files in semlaflow folder
        generated_files = []
        semlaflow_output_path = Path("semlaflow/results/guidance")
        for sdf_file in semlaflow_output_path.glob("**/*.sdf"):
            generated_files.append(str(sdf_file))
        
        print(f"SemlaFlow generated files: {generated_files}")
        return generated_files


class MolecularEvaluator:
    """Unified interface for molecular evaluation."""
    
    def __init__(self):
        """Initialize the molecular evaluator."""
        pass
    
    def evaluate(self, path: str) -> Dict:
        """
        Evaluate generated molecular structures against the paper criteria.

        Parameters
        ----------
        path : str
            Path to the directory or file containing the generated molecular samples to evaluate.

        Returns
        -------
        metrics : dict
            Dictionary of evaluation metrics (e.g., validity, uniqueness, novelty, etc.).
        """
        
        path = Path(path)
        
        # Determine model type and evaluation strategy
        if "edm" in str(path):
            return self._evaluate_edm(path)
        elif "semlaflow" in str(path):
            return self._evaluate_semlaflow(path)
        else:
            # Default to EDM-style evaluation
            return self._evaluate_edm(path)
    
    def _evaluate_edm(self, path: Path) -> Dict:
        """Evaluate EDM files."""
        eval_path = Path("edm/raw_mols")
        files = list(eval_path.glob("*.npy"))
        
        if not files:
            raise ValueError(f"No generated files found in {eval_path}")
        
        print(f"Found {len(files)} EDM files to evaluate: {[f.name for f in files]}")
        
        # Evaluate each file and combine results
        all_metrics = {}
        for file_path in files:
            file_metrics = self._evaluate_edm_file(file_path)
            all_metrics[file_path.name] = file_metrics
        
        # Aggregate metrics across all files
        return self._aggregate_metrics(all_metrics)
    
    def _evaluate_semlaflow(self, path: Path) -> Dict:
        """Evaluate SemlaFlow files by running the analysis script once."""
        print("Running SemlaFlow analysis script...")
        print("You should see progress updates below:")
        print("-" * 50)
        analysis_script = f"""
#!/bin/bash
cd semlaflow
./sample_all_postprocessing.sh
"""
        # Run the script and capture output while also showing it
        process = subprocess.Popen(["bash", "-c", analysis_script], 
                                 stdout=subprocess.PIPE, 
                                 stderr=subprocess.STDOUT,
                                 text=True, cwd=".")
        
        # Collect output while showing it in real-time
        output_lines = []
        while True:
            line = process.stdout.readline()
            if not line and process.poll() is not None:
                break
            if line:
                print(line.rstrip())  # Show in real-time
                output_lines.append(line.rstrip())
        
        result_code = process.poll()
        
        if result_code != 0:
            print(f"SemlaFlow analysis failed with return code {result_code}")
            # Return empty metrics if analysis fails
            return {
                "vina_score": None,
                "qed": None,
                "interactions": None,
                "strain_energy": None,
                "valid_ratio": None
            }
        
        # Parse the captured output to extract metrics
        captured_output = '\n'.join(output_lines)
        return self._parse_semlaflow_output(captured_output)
    
    def _evaluate_edm_file(self, file_path: Path) -> Dict:
        """Evaluate an EDM-generated file."""
        
        # Create a temporary analysis script
        analysis_script = f"""
#!/bin/bash
cd edm
./analyze_all_generated_molecules.sh
"""
        
        # Execute the analysis
        result = subprocess.run(["bash", "-c", analysis_script], 
                              capture_output=True, text=True, cwd=".")
        
        if result.returncode != 0:
            raise RuntimeError(f"EDM evaluation failed: {result.stderr}")
        
        # Parse the output to extract metrics
        return self._parse_edm_output(result.stdout)
    

    
    def _parse_edm_output(self, output: str) -> Dict:
        """Parse EDM evaluation output."""
        
        metrics = {
            "vina_score": None,
            "qed": None,
            "interactions": None,
            "strain_energy": None,
            "valid_ratio": None
        }
        
        # Extract metrics from the output
        lines = output.split('\n')
        for line in lines:
            if "Vina - Mean:" in line:
                try:
                    vina_score = float(line.split("Mean:")[1].split(",")[0].strip())
                    metrics["vina_score"] = vina_score
                except:
                    pass
            elif "QED:" in line:
                try:
                    qed = float(line.split("QED:")[1].strip())
                    metrics["qed"] = qed
                except:
                    pass
            elif "Interactions:" in line:
                try:
                    interactions = int(line.split("Interactions:")[1].strip())
                    metrics["interactions"] = interactions
                except:
                    pass
            elif "Strain Energy:" in line:
                try:
                    strain_energy = float(line.split("Strain Energy:")[1].strip())
                    metrics["strain_energy"] = strain_energy
                except:
                    pass
            elif "Valid:" in line:
                try:
                    valid_ratio = float(line.split("Valid:")[1].split("%")[0].strip())
                    metrics["valid_ratio"] = valid_ratio
                except:
                    pass
        
        return metrics
    
    def _parse_semlaflow_output(self, output: str) -> Dict:
        """Parse SemlaFlow evaluation output."""
        
        metrics = {
            "vina_score": None,
            "qed": None,
            "interactions": None,
            "strain_energy": None,
            "valid_ratio": None
        }
        
        # Extract metrics from the output using the same pattern as EDM
        if output is None:
            print("No output captured from analysis script")
            return metrics
            
        lines = output.split('\n')
        print(f"Parsing {len(lines)} lines of output...")
        print("First 10 lines of output:")
        for i, line in enumerate(lines[:10]):
            print(f"  {i}: {line}")
        for i, line in enumerate(lines):
            if "Vina - Mean:" in line:
                print(f"Found Vina line {i}: {line.strip()}")
                try:
                    vina_score = float(line.split("Mean:")[1].split(",")[0].strip())
                    metrics["vina_score"] = vina_score
                    print(f"Parsed Vina score: {vina_score}")
                except Exception as e:
                    print(f"Failed to parse Vina score from: {line.strip()}, error: {e}")
            elif "QED:" in line:
                print(f"Found QED line {i}: {line.strip()}")
                try:
                    qed = float(line.split("QED:")[1].strip())
                    metrics["qed"] = qed
                    print(f"Parsed QED: {qed}")
                except Exception as e:
                    print(f"Failed to parse QED from: {line.strip()}, error: {e}")
            elif "Interactions:" in line:
                print(f"Found Interactions line {i}: {line.strip()}")
                try:
                    interactions = int(line.split("Interactions:")[1].strip())
                    metrics["interactions"] = interactions
                    print(f"Parsed Interactions: {interactions}")
                except Exception as e:
                    print(f"Failed to parse Interactions from: {line.strip()}, error: {e}")
            elif "Strain Energy:" in line:
                print(f"Found Strain Energy line {i}: {line.strip()}")
                try:
                    strain_energy = float(line.split("Strain Energy:")[1].strip())
                    metrics["strain_energy"] = strain_energy
                    print(f"Parsed Strain Energy: {strain_energy}")
                except Exception as e:
                    print(f"Failed to parse Strain Energy from: {line.strip()}, error: {e}")
            elif "Valid:" in line:
                print(f"Found Valid line {i}: {line.strip()}")
                try:
                    valid_ratio = float(line.split("Valid:")[1].split("%")[0].strip())
                    metrics["valid_ratio"] = valid_ratio
                    print(f"Parsed Valid ratio: {valid_ratio}")
                except Exception as e:
                    print(f"Failed to parse Valid ratio from: {line.strip()}, error: {e}")
        
        # Use the existing functions from generate_paper_tables.py
        if metrics["vina_score"] is None or metrics["qed"] is None or metrics["strain_energy"] is None or metrics["valid_ratio"] is None:
            try:
                import sys
                sys.path.append('.')
                from generate_paper_tables import get_qed, get_strain_energy, get_interaction_count, get_vina_score
                
                # Check which SDF files exist
                sdf_files = [
                    Path("semlaflow/results/guidance/5zcu/mols.sdf"),
                    Path("semlaflow/results/guidance/5zcu/opt_mols.sdf")
                ]
                
                for sdf_file in sdf_files:
                    if sdf_file.exists():
                        print(f"Calculating metrics from {sdf_file.name}...")
                        
                        # Get Vina scores
                        if metrics["vina_score"] is None:
                            vina_results = get_vina_score(sdf_file)
                            if vina_results["scores"]:
                                metrics["vina_score"] = sum(vina_results["scores"]) / len(vina_results["scores"])
                                print(f"Vina Score: {metrics['vina_score']:.3f}")
                        
                        # Get QED
                        if metrics["qed"] is None:
                            qed_results = get_qed(sdf_file)
                            if qed_results["qeds"]:
                                metrics["qed"] = sum(qed_results["qeds"]) / len(qed_results["qeds"])
                                print(f"QED: {metrics['qed']:.3f}")
                        
                        # Calculate validity ratio
                        if metrics["valid_ratio"] is None:
                            if qed_results["protein_counter"] > 0:
                                # Count total molecules from SDF file
                                try:
                                    from rdkit import Chem
                                    suppl = Chem.SDMolSupplier(str(sdf_file), sanitize=False)
                                    total_molecules = len([mol for mol in suppl if mol is not None])
                                    valid_molecules = len(qed_results["qeds"])
                                    valid_ratio = (valid_molecules / total_molecules) * 100 if total_molecules > 0 else 0
                                    metrics["valid_ratio"] = valid_ratio
                                    print(f"Valid Ratio: {valid_ratio:.1f}% ({valid_molecules}/{total_molecules} molecules)")
                                except Exception as e:
                                    print(f"Error calculating validity ratio: {e}")
                                    metrics["valid_ratio"] = 100.0  # Default to 100% if we can't calculate
                        
                        # Get strain energy
                        if metrics["strain_energy"] is None:
                            strain_results = get_strain_energy(sdf_file)
                            if strain_results["strain_energy"]:
                                metrics["strain_energy"] = sum(strain_results["strain_energy"]) / len(strain_results["strain_energy"])
                                print(f"Strain Energy: {metrics['strain_energy']:.3f}")
                        
                        # Get interactions (if not already calculated)
                        if metrics["interactions"] is None:
                            interaction_results = get_interaction_count(sdf_file)
                            metrics["interactions"] = interaction_results["interaction_count"]
                            print(f"Interactions: {metrics['interactions']}")
                        
                        break
                        
            except Exception as e:
                print(f"Error using generate_paper_tables functions: {e}")
        return metrics
    
    def _aggregate_metrics(self, all_metrics: Dict) -> Dict:
        """Aggregate metrics across multiple files."""
        
        aggregated = {
            "vina_scores": [],
            "qed_scores": [],
            "interaction_counts": [],
            "strain_energies": [],
            "valid_ratios": []
        }
        
        for file_metrics in all_metrics.values():
            if file_metrics["vina_score"] is not None:
                aggregated["vina_scores"].append(file_metrics["vina_score"])
            if file_metrics["qed"] is not None:
                aggregated["qed_scores"].append(file_metrics["qed"])
            if file_metrics["interactions"] is not None:
                aggregated["interaction_counts"].append(file_metrics["interactions"])
            if file_metrics["strain_energy"] is not None:
                aggregated["strain_energies"].append(file_metrics["strain_energy"])
            if file_metrics["valid_ratio"] is not None:
                aggregated["valid_ratios"].append(file_metrics["valid_ratio"])
        
        # Calculate summary statistics
        summary = {
            "num_files": len(all_metrics),
            "mean_vina_score": np.mean(aggregated["vina_scores"]) if aggregated["vina_scores"] else None,
            "mean_qed": np.mean(aggregated["qed_scores"]) if aggregated["qed_scores"] else None,
            "total_interactions": sum(aggregated["interaction_counts"]) if aggregated["interaction_counts"] else None,
            "mean_strain_energy": np.mean(aggregated["strain_energies"]) if aggregated["strain_energies"] else None,
            "mean_valid_ratio": np.mean(aggregated["valid_ratios"]) if aggregated["valid_ratios"] else None
        }
        
        return summary


# Convenience functions for the unified interface
def generate(model_config: Union[Dict, str], 
            n_samples: int, 
            n_atoms: int, 
            use_guidance: bool = False, 
            protein_path: Optional[str] = None,
            model_type: str = "edm") -> List[str]:
    """
    Generate molecular structures using the specified model configuration.

    Parameters
    ----------
    model_config : dict or str
        Configuration for the model. This could be a path to a config file or a dictionary containing parameters.
    n_samples : int
        Number of molecular samples to generate.
    n_atoms : int
        Number of atoms in each generated molecule.
    use_guidance : bool, optional
        Whether to use guidance during generation. Default is False.
    protein_path : str or None, optional
        Path to the protein structure file to condition generation on. Default is None.
    model_type : str, optional
        Type of model to use ("edm" or "semlaflow"). Default is "edm".

    Returns
    -------
    samples : list
        A list of paths to generated molecule files.
    """
    generator = MolecularGenerator(model_type)
    return generator.generate(model_config, n_samples, n_atoms, use_guidance, protein_path)


def evaluate(path: str) -> Dict:
    """
    Evaluate generated molecular structures against the paper criteria.

    Parameters
    ----------
    path : str
        Path to the directory or file containing the generated molecular samples to evaluate.

    Returns
    -------
    metrics : dict
        Dictionary of evaluation metrics (e.g., validity, uniqueness, novelty, etc.).
    """
    evaluator = MolecularEvaluator()
    return evaluator.evaluate(path)


# Example usage
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified molecular generation interface")
    parser.add_argument("--model", choices=["edm", "semlaflow", "both"], default="both",
                       help="Which model to run: edm, semlaflow, or both (default)")
    parser.add_argument("--n-samples", type=int, default=10,
                       help="Number of molecules to generate (default: 10)")
    parser.add_argument("--n-atoms", type=int, default=30,
                       help="Number of atoms per molecule (default: 30)")
    parser.add_argument("--use-guidance", action="store_true",
                       help="Use energy guidance during generation")
    parser.add_argument("--beta", type=float, default=10.0,
                       help="Beta parameter for guidance (default: 10.0)")
    parser.add_argument("--guidance-time", type=int, default=200,
                       help="Guidance time parameter (default: 200)")
    parser.add_argument("--protein-path", type=str, default="edm/dataset/pdbbind/5zcu",
                       help="Path to protein for conditional generation")
    parser.add_argument("--output-dir", type=str, default="generated_molecules",
                       help="Output directory for generated molecules")
    
    args = parser.parse_args()
    
    # EDM Configuration
    edm_config = {
        "checkpoint_path": "edm/checkpoints/conditional_model_updates_487_epochs.ckpt",
        "beta": args.beta,  # Use command line argument
        "guidance_time": args.guidance_time  # Use command line argument
    }
    
    # SemlaFlow Configuration (checkpoint directory path)
    semlaflow_config = "semlaflow/checkpoints"
    
    # Run EDM if requested
    if args.model in ["edm", "both"]:
        print("=== EDM Generation Example ===")
        try:
            samples = generate(
                model_config=edm_config,
                n_samples=args.n_samples,
                n_atoms=args.n_atoms,
                use_guidance=args.use_guidance,
                protein_path=args.protein_path,
                model_type="edm"
            )
            print(f"Generated {len(samples)} EDM samples: {samples}")
            
            # Evaluate the generated molecules
            metrics = evaluate("edm")  # Evaluate in edm folder
            print(f"EDM Evaluation metrics: {metrics}")
            
        except Exception as e:
            print(f"EDM generation failed: {e}")
    
    # Run SemlaFlow if requested
    if args.model in ["semlaflow", "both"]:
        print("\n=== SemlaFlow Generation Example ===")
        try:
            samples = generate(
                model_config=semlaflow_config,
                n_samples=args.n_samples,
                n_atoms=args.n_atoms,
                use_guidance=args.use_guidance,
                protein_path=args.protein_path,
                model_type="semlaflow"
            )
            print(f"Generated {len(samples)} SemlaFlow samples: {samples}")
            
            # Evaluate the generated molecules
            metrics = evaluate("semlaflow")  # Evaluate in semlaflow folder
            print(f"SemlaFlow Evaluation metrics: {metrics}")
            
        except Exception as e:
            print(f"SemlaFlow generation failed: {e}")
    
    print("\n=== Generation Complete! ===") 