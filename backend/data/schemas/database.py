"""
Bitcoin Price Predictor Database Schema

This module defines the SQLAlchemy database models for storing Bitcoin market data,
technical indicators, and ML model predictions. The schema is designed for daily
Bitcoin price prediction using LSTM neural networks.

Classes:
    MarketData: Stores daily OHLCV Bitcoin price data
    TechnicalIndicators: Stores computed technical analysis indicators
    Predictions: Stores ML model predictions and accuracy metrics

Author: Nicolas Vega
Created: 2024-09-18
"""

from sqlalchemy import create_engine, Column, Integer, Float, String, Date, DateTime, Boolean, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, sessionmaker
from datetime import datetime
from typing import Optional

Base = declarative_base()
  
class MarketData(Base):
    """
    Daily Bitcoin market data model.
    
    Stores OHLCV (Open, High, Low, Close, Volume) data for Bitcoin with additional
    derived metrics like volatility and price change percentages. This serves as
    the primary data source for ML model training and prediction.
    
    Attributes:
        id (int): Primary key, auto-incrementing
        date (Date): Trading date (unique constraint ensures one record per day)
        open_price (float): Opening price in USD
        high_price (float): Highest price during the day in USD
        low_price (float): Lowest price during the day in USD
        close_price (float): Closing price in USD
        volume_24h (float): 24-hour trading volume
        price_change_percent (float): Daily price change percentage
        volatility (float): Daily price volatility (high-low range)
        is_outlier (bool): Flag indicating if data point is statistical outlier
        data_source (str): Source of the data (default: "coingecko")
        created_at (DateTime): Timestamp when record was created
        
    Relationships:
        technical_indicators: One-to-many relationship with TechnicalIndicators
    
    Example:
        >>> market_data = MarketData(
        ...     date=date(2024, 9, 18),
        ...     open_price=45000.0,
        ...     high_price=46000.0,
        ...     low_price=44000.0,
        ...     close_price=45500.0,
        ...     volume_24h=1000000.0
        ... )
    """
    __tablename__ = "market_data"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(Date, nullable=False, unique=True, index=True)  # Fixed typo: was "data"
    
    # OHLCV data - core price information (Fixed syntax)
    open_price = Column(Float, nullable=False)
    close_price = Column(Float, nullable=False)
    high_price = Column(Float, nullable=False)
    low_price = Column(Float, nullable=False)
    volume_24h = Column(Float, nullable=True)  # Made nullable in case volume unavailable
    
    # Derived metrics for analysis
    price_change_percent = Column(Float, nullable=True)
    volatility = Column(Float, nullable=True)
    
    # Data quality flags
    is_outlier = Column(Boolean, default=False)
    data_source = Column(String(50), default="coingecko")
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    technical_indicators = relationship("TechnicalIndicators", back_populates="market_data")

    def __repr__(self) -> str:
        """String representation of MarketData instance."""
        return f"<MarketData(date={self.date}, close_price={self.close_price})>"
    
class TechnicalIndicators(Base):
    """
    Technical analysis indicators for Bitcoin market data.
    
    Stores computed technical indicators used as features for ML model training.
    Each record corresponds to one MarketData entry and contains derived metrics
    like moving averages, RSI, and volatility measures.
    
    Attributes:
        id (int): Primary key, auto-incrementing
        market_data_id (int): Foreign key reference to MarketData.id
        sma_7 (float): 7-day Simple Moving Average
        sma_30 (float): 30-day Simple Moving Average
        rsi_14 (float): 14-day Relative Strength Index (0-100)
        volatility_30d (float): 30-day rolling volatility
        created_at (DateTime): Timestamp when indicators were calculated
        
    Relationships:
        market_data: Many-to-one relationship with MarketData
        
    Notes:
        - Indicators may be None for early dates with insufficient historical data
        - RSI values range from 0 (oversold) to 100 (overbought)
        - Moving averages help identify trend direction
        - Volatility measures market uncertainty and risk
        
    Example:
        >>> indicators = TechnicalIndicators(
        ...     market_data_id=1,
        ...     sma_7=45250.0,
        ...     sma_30=44800.0,
        ...     rsi_14=65.5,
        ...     volatility_30d=0.045
        ... )
    """
    __tablename__ = "technical_indicators"

    id = Column(Integer, primary_key=True, autoincrement=True)
    market_data_id = Column(Integer, ForeignKey("market_data.id"), nullable=False)

    # Technical indicators for ML features
    sma_7 = Column(Float, nullable=True)    # 7-day Simple Moving Average
    sma_30 = Column(Float, nullable=True)   # 30-day Simple Moving Average
    rsi_14 = Column(Float, nullable=True)   # 14-day Relative Strength Index
    volatility_30d = Column(Float, nullable=True)  # 30-day rolling volatility

    created_at = Column(DateTime, default=datetime.utcnow)
    market_data = relationship("MarketData", back_populates="technical_indicators")

    def __repr__(self) -> str:
        """String representation of TechnicalIndicators instance."""
        return f"<TechnicalIndicators(market_data_id={self.market_data_id}, rsi_14={self.rsi_14})>"

class Predictions(Base):
    """
    ML model predictions and accuracy tracking.
    
    Stores predictions made by LSTM models for Bitcoin price direction (up/down)
    along with confidence scores and actual outcomes for backtesting and model
    performance evaluation.
    
    Attributes:
        id (int): Primary key, auto-incrementing
        created_at (DateTime): Timestamp when prediction was made
        prediction_for (Date): Target date for the prediction (typically next day)
        predicted_direction (int): Predicted price direction (0=down, 1=up)
        confidence_score (float): Model confidence level (0.0 to 1.0)
        actual_direction (int): Actual price direction (filled after target date)
        accuracy (bool): Whether prediction was correct (filled after validation)
        model_version (str): Version identifier of the model that made prediction
        
    Notes:
        - predicted_direction: 0 indicates predicted price decrease, 1 indicates increase
        - confidence_score: Higher values indicate more certain predictions
        - actual_direction and accuracy are populated after the prediction date
        - model_version helps track performance across different model iterations
        
    Example:
        >>> prediction = Predictions(
        ...     prediction_for=date(2024, 9, 19),
        ...     predicted_direction=1,
        ...     confidence_score=0.75,
        ...     model_version="LSTM_v1.0"
        ... )
    """
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    prediction_for = Column(Date, nullable=False)

    # Prediction data
    predicted_direction = Column(Integer, nullable=False)  # 0=down, 1=up
    confidence_score = Column(Float, nullable=False)       # 0.0 to 1.0

    # Validation data (filled after prediction date)
    actual_direction = Column(Integer, nullable=True)      # 0=down, 1=up
    accuracy = Column(Boolean, nullable=True)              # True if correct

    # Model metadata
    model_version = Column(String(50), nullable=False)

    def __repr__(self) -> str:
        """String representation of Predictions instance."""
        direction = "UP" if self.predicted_direction == 1 else "DOWN"
        return f"<Predictions(date={self.prediction_for}, direction={direction}, confidence={self.confidence_score})>"
    
def create_database(database_url: str = "sqlite:///bitcoin_data.db") -> object:
    """
    Create database engine and initialize all tables.
    
    Creates a SQLAlchemy engine for the specified database URL and initializes
    all tables defined in this schema. Uses SQLite by default for development,
    but can be configured for PostgreSQL or other databases in production.
    
    Args:
        database_url (str): SQLAlchemy database URL. Defaults to SQLite file.
                           Examples:
                           - SQLite: "sqlite:///bitcoin_data.db"
                           - PostgreSQL: "postgresql://user:pass@localhost/dbname"
                           - MySQL: "mysql://user:pass@localhost/dbname"
    
    Returns:
        Engine: SQLAlchemy engine object for database connections
        
    Raises:
        SQLAlchemyError: If database connection or table creation fails
        
    Example:
        >>> engine = create_database("sqlite:///test.db")
        >>> # Tables are now created and ready for use
    """
    engine = create_engine(database_url)
    Base.metadata.create_all(engine)
    return engine


def get_session(engine) -> object:
    """
    Create a new database session for transactions.
    
    Creates a SQLAlchemy session bound to the provided engine. Sessions are
    used for querying, inserting, updating, and deleting database records.
    Remember to close sessions when done to prevent connection leaks.
    
    Args:
        engine: SQLAlchemy engine object from create_database()
        
    Returns:
        Session: SQLAlchemy session object for database operations
        
    Example:
        >>> engine = create_database()
        >>> session = get_session(engine)
        >>> try:
        ...     # Perform database operations
        ...     market_data = session.query(MarketData).first()
        ... finally:
        ...     session.close()
        
    Note:
        Always close sessions when done or use context managers:
        >>> with get_session(engine) as session:
        ...     # Operations here
        ...     pass  # Session automatically closed
    """
    Session = sessionmaker(bind=engine)
    return Session()


def validate_market_data(data: dict) -> bool:
    """
    Validate market data before database insertion.
    
    Performs data quality checks on market data to ensure it meets basic
    requirements for Bitcoin price data. Helps prevent invalid data from
    corrupting the database and ML training dataset.
    
    Args:
        data (dict): Dictionary containing market data fields
                    Required keys: open_price, high_price, low_price, close_price
                    Optional keys: volume_24h, date
    
    Returns:
        bool: True if data passes validation, False otherwise
        
    Validation Rules:
        - All prices must be positive numbers
        - High price >= Low price
        - High price >= Open price and Close price
        - Low price <= Open price and Close price
        - Volume (if provided) must be non-negative
        - Prices must be within reasonable Bitcoin ranges ($1 - $1,000,000)
        
    Example:
        >>> data = {
        ...     "open_price": 45000.0,
        ...     "high_price": 46000.0,
        ...     "low_price": 44000.0,
        ...     "close_price": 45500.0,
        ...     "volume_24h": 1000000.0
        ... }
        >>> is_valid = validate_market_data(data)
        >>> print(is_valid)  # True
    """
    required_fields = ['open_price', 'high_price', 'low_price', 'close_price']
    
    # Check required fields exist
    for field in required_fields:
        if field not in data or data[field] is None:
            return False
    
    # Extract values for validation
    open_price = data['open_price']
    high_price = data['high_price']
    low_price = data['low_price']
    close_price = data['close_price']
    volume = data.get('volume_24h', 0)
    
    # Validate price ranges (Bitcoin reasonable bounds)
    MIN_PRICE = 1.0
    MAX_PRICE = 1000000.0
    
    prices = [open_price, high_price, low_price, close_price]
    
    # All prices must be positive and within bounds
    if any(price <= 0 or price < MIN_PRICE or price > MAX_PRICE for price in prices):
        return False
    
    # High/Low validation
    if high_price < low_price:
        return False
        
    # High must be >= Open and Close
    if high_price < open_price or high_price < close_price:
        return False
        
    # Low must be <= Open and Close  
    if low_price > open_price or low_price > close_price:
        return False
    
    # Volume validation (if provided)
    if volume is not None and volume < 0:
        return False
    
    return True