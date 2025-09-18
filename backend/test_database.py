"""
Database Schema Test Script

This script tests the Bitcoin predictor database schema to ensure:
1. Database tables are created correctly
2. Data insertion works properly
3. Relationships between tables function
4. Data validation catches errors
5. Queries return expected results

Run this test before proceeding to API development.
"""

import sys
import os
from datetime import date, datetime

# Add the current directory to Python path so we can import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.schemas.database import (
    create_database, 
    get_session, 
    MarketData, 
    TechnicalIndicators, 
    Predictions,
    validate_market_data
)

def test_database_creation():
    """Test database and table creation."""
    print("Testing database creation...")
    
    try:
        # Create test database
        engine = create_database("sqlite:///test_bitcoin.db")
        print("Database engine created successfully")
        
        # Test session creation
        session = get_session(engine)
        print("Database session created successfully")
        
        session.close()
        return engine
        
    except Exception as e:
        print(f"Database creation failed: {e}")
        return None

def test_market_data_insertion(engine):
    """Test MarketData table insertion and validation."""
    print("\n esting MarketData insertion...")
    
    session = get_session(engine)
    
    try:
        # Create sample market data
        sample_data = MarketData(
            date=date(2024, 9, 18),
            open_price=45000.0,
            high_price=46000.0,
            low_price=44000.0,
            close_price=45500.0,
            volume_24h=1000000.0,
            price_change_percent=1.11,
            volatility=2000.0
        )
        
        session.add(sample_data)
        session.commit()
        print("MarketData record inserted successfully")
        
        # Test retrieval
        retrieved = session.query(MarketData).filter(MarketData.date == date(2024, 9, 18)).first()
        if retrieved:
            print(f"MarketData retrieved: {retrieved}")
            print(f"   - Date: {retrieved.date}")
            print(f"   - Close Price: ${retrieved.close_price:,.2f}")
            print(f"   - Volume: {retrieved.volume_24h:,.0f}")
            return retrieved.id
        else:
            print("Failed to retrieve MarketData")
            return None
            
    except Exception as e:
        print(f"MarketData insertion failed: {e}")
        session.rollback()
        return None
    finally:
        session.close()

def test_technical_indicators(engine, market_data_id):
    """Test TechnicalIndicators table and relationships."""
    print("\n Testing TechnicalIndicators...")
    
    if not market_data_id:
        print("No market_data_id provided, skipping technical indicators test")
        return
    
    session = get_session(engine)
    
    try:
        # Create technical indicators
        indicators = TechnicalIndicators(
            market_data_id=market_data_id,
            sma_7=45250.0,
            sma_30=44800.0,
            rsi_14=65.5,
            volatility_30d=0.045
        )
        
        session.add(indicators)
        session.commit()
        print("TechnicalIndicators record inserted successfully")
        
        # Test relationship - get market data with indicators
        market_data = session.query(MarketData).filter(MarketData.id == market_data_id).first()
        if market_data and market_data.technical_indicators:
            indicator = market_data.technical_indicators[0]
            print(f"Relationship working: MarketData → TechnicalIndicators")
            print(f"   - SMA 7: ${indicator.sma_7:,.2f}")
            print(f"   - RSI 14: {indicator.rsi_14}")
            
    except Exception as e:
        print(f"TechnicalIndicators test failed: {e}")
        session.rollback()
    finally:
        session.close()

def test_predictions(engine):
    """Test Predictions table."""
    print("\n Testing Predictions...")
    
    session = get_session(engine)
    
    try:
        # Create sample prediction
        prediction = Predictions(
            prediction_for=date(2024, 9, 19),
            predicted_direction=1,  # UP
            confidence_score=0.75,
            model_version="LSTM_v1.0"
        )
        
        session.add(prediction)
        session.commit()
        print("Predictions record inserted successfully")
        
        # Test retrieval and representation
        retrieved = session.query(Predictions).first()
        if retrieved:
            print(f"Prediction retrieved: {retrieved}")
            
    except Exception as e:
        print(f"Predictions test failed: {e}")
        session.rollback()
    finally:
        session.close()

def test_data_validation():
    """Test the data validation function."""
    print("\n Testing data validation...")
    
    # Test valid data
    valid_data = {
        "open_price": 45000.0,
        "high_price": 46000.0,
        "low_price": 44000.0,
        "close_price": 45500.0,
        "volume_24h": 1000000.0
    }
    
    if validate_market_data(valid_data):
        print("Valid data passed validation")
    else:
        print("Valid data failed validation")
    
    # Test invalid data - high < low
    invalid_data = {
        "open_price": 45000.0,
        "high_price": 44000.0,  # Invalid: high < low
        "low_price": 46000.0,
        "close_price": 45500.0
    }
    
    if not validate_market_data(invalid_data):
        print("Invalid data correctly rejected")
    else:
        print("Invalid data incorrectly accepted")
    
    # Test missing fields
    incomplete_data = {
        "open_price": 45000.0,
        # Missing required fields
    }
    
    if not validate_market_data(incomplete_data):
        print("Incomplete data correctly rejected")
    else:
        print("Incomplete data incorrectly accepted")

def test_queries(engine):
    """Test various database queries."""
    print("\n Testing database queries...")
    
    session = get_session(engine)
    
    try:
        # Count records
        market_count = session.query(MarketData).count()
        indicator_count = session.query(TechnicalIndicators).count()
        prediction_count = session.query(Predictions).count()
        
        print(f"Query results:")
        print(f"   - MarketData records: {market_count}")
        print(f"   - TechnicalIndicators records: {indicator_count}")
        print(f"   - Predictions records: {prediction_count}")
        
        # Test join query
        results = session.query(MarketData, TechnicalIndicators).join(TechnicalIndicators).all()
        print(f"   - Joined records: {len(results)}")
        
    except Exception as e:
        print(f"Query test failed: {e}")
    finally:
        session.close()

def cleanup_test_database():
    """Clean up test database file."""
    try:
        if os.path.exists("test_bitcoin.db"):
            os.remove("test_bitcoin.db")
            print("Test database cleaned up")
    except Exception as e:
        print(f"Cleanup warning: {e}")

def main():
    """Run all database tests."""
    print(" Starting Bitcoin Predictor Database Tests")
    print("=" * 50)
    
    # Clean up any existing test database
    cleanup_test_database()
    
    # Run tests
    engine = test_database_creation()
    if not engine:
        print("Database creation failed. Stopping tests.")
        return
    
    market_data_id = test_market_data_insertion(engine)
    test_technical_indicators(engine, market_data_id)
    test_predictions(engine)
    test_data_validation()
    test_queries(engine)
    
    print("\n" + "=" * 50)
    print("Database tests completed!")
    
    
    # Cleanup
    cleanup_test_database()

if __name__ == "__main__":
    main()