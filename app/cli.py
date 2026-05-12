import typer
import json
import requests
from datetime import datetime
import time
from typing import Optional
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich.layout import Layout

app = typer.Typer()
console = Console()

def create_vehicle_table(vehicles):
    table = Table(title="Emergency Vehicles")
    table.add_column("ID", style="cyan")
    table.add_column("Type", style="green")
    table.add_column("Number", style="yellow")
    table.add_column("Status", style="magenta")
    table.add_column("Location", style="blue")
    
    for vehicle in vehicles:
        table.add_row(
            vehicle["id"],
            vehicle["type"],
            vehicle["vehicle_number"],
            vehicle["status"],
            f"{vehicle['current_location']['street_name']}, {vehicle['current_location']['city']}"
        )
    return table

def create_signal_table(signals):
    table = Table(title="Traffic Signals")
    table.add_column("ID", style="cyan")
    table.add_column("Location", style="blue")
    table.add_column("Status", style="magenta")
    table.add_column("Emergency Override", style="red")
    
    for signal in signals:
        table.add_row(
            signal["id"],
            f"{signal['location']['street_name']}, {signal['location']['city']}",
            signal["status"],
            str(signal["emergency_override"])
        )
    return table

@app.command()
def register_vehicle(
    type: str = typer.Option(..., help="Type of vehicle (ambulance/fire_truck/police_car)"),
    number: str = typer.Option(..., help="Vehicle number"),
    driver: str = typer.Option(..., help="Driver name"),
    destination: Optional[str] = typer.Option(None, help="Destination"),
):
    """Register a new emergency vehicle"""
    vehicle_data = {
        "type": type,
        "current_location": {
            "latitude": 12.9716,
            "longitude": 77.5946,
            "street_name": "Main Street",
            "city": "Bangalore",
            "timestamp": datetime.now().isoformat()
        },
        "status": "active",
        "priority_level": 1,
        "vehicle_number": number,
        "driver_name": driver,
        "destination": destination
    }
    
    response = requests.post("http://localhost:8000/emergency-vehicle/register", json=vehicle_data)
    if response.status_code == 200:
        console.print(Panel(f"[green]Vehicle registered successfully![/green]\nID: {response.json()['id']}"))
    else:
        console.print(Panel(f"[red]Error registering vehicle: {response.text}[/red]"))

@app.command()
def list_vehicles():
    """List all registered vehicles"""
    response = requests.get("http://localhost:8000/emergency-vehicles")
    if response.status_code == 200:
        console.print(create_vehicle_table(response.json()))
    else:
        console.print(Panel(f"[red]Error fetching vehicles: {response.text}[/red]"))

@app.command()
def track_vehicle(vehicle_id: str):
    """Track a specific vehicle in real-time"""
    try:
        with Live(auto_refresh=False) as live:
            while True:
                response = requests.get(f"http://localhost:8000/emergency-vehicle/{vehicle_id}/current-status")
                if response.status_code == 200:
                    vehicle = response.json()
                    layout = Layout()
                    layout.split(
                        Layout(name="header", size=3),
                        Layout(name="body"),
                        Layout(name="footer", size=3)
                    )
                    
                    layout["header"].update(Panel(f"[bold blue]Tracking Vehicle: {vehicle['vehicle_number']}[/bold blue]"))
                    layout["body"].update(Panel(
                        f"Type: {vehicle['type']}\n"
                        f"Driver: {vehicle['driver_name']}\n"
                        f"Status: {vehicle['status']}\n"
                        f"Location: {vehicle['current_location']['street_name']}, {vehicle['current_location']['city']}\n"
                        f"Coordinates: {vehicle['current_location']['latitude']}, {vehicle['current_location']['longitude']}"
                    ))
                    layout["footer"].update(Panel("[yellow]Press Ctrl+C to stop tracking[/yellow]"))
                    
                    live.update(layout, refresh=True)
                time.sleep(2)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped tracking vehicle[/yellow]")

@app.command()
def simulate_movement(
    vehicle_id: str,
    start_lat: float = typer.Option(12.9716, help="Starting latitude"),
    start_lon: float = typer.Option(77.5946, help="Starting longitude"),
    end_lat: float = typer.Option(12.9720, help="Ending latitude"),
    end_lon: float = typer.Option(77.5950, help="Ending longitude"),
):
    """Simulate vehicle movement between two points"""
    movement_data = {
        "start_location": {
            "latitude": start_lat,
            "longitude": start_lon,
            "street_name": "Main Street",
            "city": "Bangalore",
            "timestamp": datetime.now().isoformat()
        },
        "end_location": {
            "latitude": end_lat,
            "longitude": end_lon,
            "street_name": "Main Street",
            "city": "Bangalore",
            "timestamp": datetime.now().isoformat()
        }
    }
    
    response = requests.post(
        f"http://localhost:8000/emergency-vehicle/{vehicle_id}/simulate-movement",
        json=movement_data
    )
    if response.status_code == 200:
        console.print(Panel("[green]Movement simulation started![/green]"))
    else:
        console.print(Panel(f"[red]Error starting simulation: {response.text}[/red]"))

@app.command()
def request_priority(vehicle_id: str):
    """Request priority passage for a vehicle"""
    response = requests.post(f"http://localhost:8000/emergency-vehicle/{vehicle_id}/request-priority")
    if response.status_code == 200:
        console.print(Panel("[green]Priority passage granted![/green]"))
    else:
        console.print(Panel(f"[red]Error requesting priority: {response.text}[/red]"))

if __name__ == "__main__":
    app() 